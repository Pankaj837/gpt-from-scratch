import math

import pytest
import torch

import gpt_from_scratch as g


def tiny_model(vocab_size, block_size=8, seed=0):
    torch.manual_seed(seed)
    return g.MiniGPT(vocab_size, block_size, embedding_dim=32, n_heads=4, n_layers=2, dropout=0.0)


def test_tokenizer_round_trip():
    tok = g.CharTokenizer("hello world")
    assert tok.chars == sorted(set("hello world"))
    assert tok.vocab_size == 8
    assert tok.decode(tok.encode("low hold")) == "low hold"


@pytest.mark.parametrize("n", [10, 30, 66, 67, 500])
def test_block_size_matches_original_formula_for_normal_texts(n):
    assert g.choose_block_size(n) == min(64, max(8, n - 2))


@pytest.mark.parametrize("n", [2, 3, 5, 9])
def test_block_size_leaves_room_for_a_target_on_tiny_texts(n):
    block = g.choose_block_size(n)
    assert 1 <= block <= n - 1
    x, y = g.get_batch(torch.arange(n), 3, block)  # the original crashed here for n <= 8
    assert x.shape == y.shape == (3, block)


def test_block_size_rejects_single_character():
    with pytest.raises(ValueError):
        g.choose_block_size(1)


def test_get_batch_targets_are_inputs_shifted_by_one():
    data = torch.arange(100)
    x, y = g.get_batch(data, 16, 10, generator=torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (16, 10)
    torch.testing.assert_close(y[:, :-1], x[:, 1:])
    torch.testing.assert_close(y[:, -1], x[:, -1] + 1)
    assert int(y.max()) <= 99


def test_attention_is_causal():
    model = tiny_model(vocab_size=10).eval()
    x = torch.randint(0, 10, (2, 8))
    x2 = x.clone()
    x2[:, 5:] = (x2[:, 5:] + 1) % 10  # change only the future
    torch.testing.assert_close(model(x)[:, :5], model(x2)[:, :5])
    assert not torch.allclose(model(x)[:, 5:], model(x2)[:, 5:])


def test_block_keeps_the_residual_stream():
    # Regression test: the block used to overwrite x with ln1(x) before the residual add.
    block = g.TransformerBlock(16, 4, dropout=0.0).eval()
    torch.nn.init.zeros_(block.proj.weight)
    torch.nn.init.zeros_(block.proj.bias)
    torch.nn.init.zeros_(block.ff[2].weight)
    torch.nn.init.zeros_(block.ff[2].bias)
    x = torch.randn(2, 5, 16) * 3 + 1
    torch.testing.assert_close(block(x), x)


def test_logits_shape():
    model = tiny_model(vocab_size=7)
    assert model(torch.zeros(3, 8, dtype=torch.long)).shape == (3, 8, 7)


def test_generate_crops_context_and_is_reproducible():
    model = tiny_model(vocab_size=5, block_size=4)
    start = torch.zeros(1, 2, dtype=torch.long)
    greedy = model.generate(start, max_new=10)
    assert greedy.shape == (1, 12)
    torch.testing.assert_close(model.generate(start, max_new=10), greedy)

    a = model.generate(start, 10, temperature=1.0, generator=torch.Generator().manual_seed(1))
    b = model.generate(start, 10, temperature=1.0, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(a, b)
    assert int(a.max()) < 5


def test_training_memorises_a_short_text():
    text = "the cat sat on the mat. " * 4
    tok = g.CharTokenizer(text)
    data = torch.tensor(tok.encode(text))
    model = tiny_model(tok.vocab_size, block_size=g.choose_block_size(len(data), 16))
    losses = g.train(
        model, data, num_iters=300, batch_size=8, lr=3e-3, log_every=0, generator=torch.Generator().manual_seed(0)
    )
    assert sum(losses[-20:]) / 20 < 0.3 < losses[0]
    out = model.generate(torch.tensor([tok.encode(text[:16])]), max_new=24)[0].tolist()
    assert tok.decode(out) == text[:40]


def test_main_with_text_argument(capsys):
    text = "abcdefghij" * 8
    out = g.main(["--text", text, "--iters", "3", "--max-new-tokens", "5"])
    assert len(out) == g.PROMPT_CHARS + 5 and out.startswith(text[:60])
    assert "Generated Text" in capsys.readouterr().out


def test_read_text_sources(tmp_path, monkeypatch):
    f = tmp_path / "input.txt"
    f.write_text("line one\nline two\n", encoding="utf-8")
    assert g.read_text(g.argparse.Namespace(text_file=str(f), text=None)) == "line one\nline two\n"
    assert g.read_text(g.argparse.Namespace(text_file=None, text="inline")) == "inline"
    monkeypatch.setattr("builtins.input", lambda prompt: "typed")
    assert g.read_text(g.argparse.Namespace(text_file=None, text=None)) == "typed"


def test_evaluate_loss_scores_every_character_once():
    torch.manual_seed(0)
    model = g.MiniGPT(vocab_size=7, block_size=8, embedding_dim=16, n_heads=2, n_layers=1)
    data = torch.randint(7, (45,))
    by_hand, scored = 0.0, 0
    model.eval()
    for i in range(0, 44, 8):
        x, y = data[i : min(i + 8, 44)], data[i + 1 : min(i + 8, 44) + 1]
        by_hand += torch.nn.functional.cross_entropy(model(x[None])[0], y, reduction="sum").item()
        scored += len(y)
    assert scored == 44
    for batch_size in (1, 4, 64):
        assert abs(g.evaluate_loss(model, data, batch_size) - by_hand / 44) < 1e-5


def test_ngram_baseline():
    # an unseen context-free guess is uniform, a repeating text becomes predictable, and probabilities sum to 1
    assert abs(g.ngram_loss([0, 1] * 200, [0, 1] * 50, 2, order=1)) < 0.02
    train = [0, 1, 2, 0, 2, 1, 0, 1]
    total = sum(math.exp(-g.ngram_loss(train, [0, c], 4, order=1)) for c in range(4))
    assert abs(total - 1) < 1e-9


def test_main_holds_out_the_end_of_the_text(capsys, monkeypatch):
    text = "abcdefghij" * 18 + "jihgfedcba" * 2
    seen = {}
    monkeypatch.setattr(g, "train", lambda model, data, *a, **k: seen.update(train=data.tolist()))
    monkeypatch.setattr(g, "evaluate_loss", lambda model, data: float(data.tolist() == ids[180:]))
    monkeypatch.setattr(g, "ngram_loss", lambda *args: seen.setdefault("ngram", []).append(args) or 0.0)
    ids = g.CharTokenizer(text).encode(text)
    g.main(["--text", text, "--val-fraction", "0.1", "--max-new-tokens", "1", "--block-size", "8"])
    assert seen["train"] == ids[:180]
    assert seen["ngram"] == [(ids[:180], ids[180:], 10, order) for order in (1, 2, 3, 4, 5)]
    out = capsys.readouterr().out
    assert "Held-out loss on the last 20 characters: 1.0000" in out
    assert "Loss on the first 20 training characters: 0.0000" in out


@pytest.mark.parametrize("flags", [["--val-fraction", "1.5"], ["--val-fraction", "-0.1"], ["--temperature", "-1"]])
def test_main_rejects_impossible_settings(flags):
    with pytest.raises(SystemExit):
        g.main(["--text", "abcdefghij" * 20, "--iters", "0", "--max-new-tokens", "1", *flags])


def test_attention_matches_pytorch():
    torch.manual_seed(0)
    head = g.SelfAttention(32, 8, dropout=0.0)
    x = torch.randn(2, 6, 32)
    expected = torch.nn.functional.scaled_dot_product_attention(
        head.query(x), head.key(x), head.value(x), is_causal=True
    )
    torch.testing.assert_close(head(x), expected)


def test_block_uses_every_head_and_both_layer_norms():
    torch.manual_seed(0)
    block = g.TransformerBlock(32, 4, dropout=0.0)
    x = torch.randn(2, 5, 32) * 3 + 1
    h = block.ln1(x)
    after_attention = x + block.proj(torch.cat([block.heads[i](h) for i in range(4)], dim=-1))
    torch.testing.assert_close(block(x), after_attention + block.ff(block.ln2(after_attention)))


def test_model_adds_positions_and_normalises_before_the_output():
    model = tiny_model(5)
    same = model(torch.zeros(1, 8, dtype=torch.long))[0]
    assert not torch.allclose(same[0], same[5])  # equal characters at different positions differ
    fed_to_output = []
    model.fc.register_forward_pre_hook(lambda module, args: fed_to_output.append(args[0]))
    model(torch.zeros(1, 8, dtype=torch.long))
    torch.testing.assert_close(fed_to_output[0].mean(-1), torch.zeros(1, 8), atol=1e-5, rtol=0)


def test_dropout_is_on_in_training_and_off_when_scoring_or_generating(monkeypatch):
    torch.manual_seed(0)
    model = g.MiniGPT(5, 8, 32, 4, 2, dropout=0.5)
    data = torch.randint(5, (50,))
    assert g.evaluate_loss(model.train(), data) == g.evaluate_loss(model.train(), data)
    model.train()
    model.generate(data[None, :4], 1)
    assert not model.training
    modes = []
    monkeypatch.setattr(model.fc, "forward", lambda x, fc=model.fc.forward: modes.append(model.training) or fc(x))
    g.train(model, data, num_iters=2, batch_size=2, log_every=0)
    assert modes == [True, True]


def test_temperature_controls_the_sampling():
    model = tiny_model(5)
    start = torch.zeros(1, 2, dtype=torch.long)
    assert torch.equal(model.generate(start, 20, temperature=1e-4), model.generate(start, 20))
    hot = model.generate(start, 200, temperature=1e4, generator=torch.Generator().manual_seed(0))
    assert len(hot.unique()) == 5  # close to uniform, so every character turns up


def test_generate_needs_a_prompt():
    with pytest.raises(ValueError):
        tiny_model(5).generate(torch.zeros(1, 0, dtype=torch.long), 3)


def test_ngram_baseline_uses_its_whole_context():
    # The character after "a" depends on the one before it, so 2 characters of context beat 1.
    text = [0, 0, 1, 1] * 100
    assert g.ngram_loss(text, text, 2, order=2) < 0.1 < 0.5 < g.ngram_loss(text, text, 2, order=1)
