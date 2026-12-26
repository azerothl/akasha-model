import pytest


def test_feedback_is_free_running_differentiable_and_locks_first():
    torch = pytest.importorskip("torch")
    from akasha_model.refeed import Feedback, feedback_loss
    from akasha_model.stream_forecast import NextContext

    torch.manual_seed(29)
    model = Feedback(NextContext())
    seq = torch.randn(4, 3, 384)
    bank = torch.nn.functional.normalize(torch.randn(6, 384), dim=1)
    codes = torch.randn_like(bank)
    inputs = []

    def capture(_module, args, out):
        out.retain_grad()
        inputs.append((args[0], out))

    hook = model.adapter.register_forward_hook(capture)
    pred = model(seq, bank, codes)
    hook.remove()
    assert pred.shape == (4, 3, 384)
    y = torch.tensor([[-1, -1, 0]] * 4)
    feedback_loss(pred, y, bank).backward()
    assert inputs[0][1].grad.abs().sum() > 0
    assert all(p.grad is None for p in model.first.parameters())
    assert feedback_loss(pred, torch.full_like(y, -1), bank) == 0
    # Greedy feedback reproduces the original text re-encoding control.
    greedy = model(seq, bank, codes, k=1)
    original = model.first(seq)
    choice = (original @ bank.T).argmax(-1)
    shifted = torch.cat((seq[:, 1:], codes[choice, None]), 1)
    torch.testing.assert_close(greedy[:, 1], model.first(shifted))
    with torch.no_grad():
        model.adapter[-1].bias.fill_(1)
    locked = model(seq, bank, codes, lock_first=True)
    torch.testing.assert_close(locked[:, 0], original)
    assert not torch.allclose(locked[:, 1], pred[:, 1])
    with pytest.raises(ValueError):
        model(seq, bank, codes, k=7)


def test_selective_teaching_cannot_override_clear_wins_or_ambiguous_labels():
    torch = pytest.importorskip("torch")
    from akasha_model.refeed import selective_distill, tiers

    a = torch.tensor([[2.0, 0.0], [0.0, 2.0], [0.0, 2.0], [0.0, 2.0]])
    teacher = a.flip(1)
    teacher[-1] = a[-1]
    y = torch.zeros(4, dtype=torch.long)
    margin = torch.tensor([0.1, 0.1, 0.01, 0.1])
    masks = tiers(a, teacher, y, margin)
    assert [m.nonzero().flatten().tolist() for m in masks] == [[0], [1], [2]]
    scores = a.clone().requires_grad_()
    selective_distill(scores, a, teacher, y, margin).backward()
    assert scores.grad[1, 0] < scores.grad[3, 0] < 0
    torch.testing.assert_close(scores.grad[2], torch.zeros(2), atol=1e-6, rtol=0)
    assert scores.grad[0, 0] < 0


def test_supported_relation_abstains_without_turning_static_or_missing_into_unknown():
    torch = pytest.importorskip("torch")
    from akasha_model.foresight import Decision
    from akasha_model.refeed import SupportedRelation

    class Memory:
        @staticmethod
        def relation(link):
            return 100 * link[..., :4]

    head = Decision(1)
    torch.nn.init.zeros_(head.relation.weight)
    torch.nn.init.zeros_(head.relation.bias)
    keys = torch.eye(384)[:4]
    resolver = SupportedRelation(head, list(keys.split(1)))
    link = torch.stack(
        [keys[0], keys[0] + keys[1], -keys[1], keys[2], keys[0] * 0, keys[0] * 0, keys[0] * 0.001]
    )
    mask = torch.tensor([True, True, True, True, True, False, True])
    a = torch.tensor([[100.0, 0.0]]).expand(7, -1)
    p, s = resolver(Memory(), a, a.flip(-1), link, mask)
    assert s.argmax(1).tolist() == [0, 4, 4, 2, 0, 1, 4]
    torch.testing.assert_close(s.sum(1), torch.ones(7))
    torch.testing.assert_close(s[:, 0], p.sum(1))
    assert p[[1, 2, 6]].sum() == 0


def test_fold_assignment_groups_duplicate_contexts_and_ignores_labels():
    pytest.importorskip("torch")
    from akasha_model.refeed import folds

    rows = [{"context": {"k": i, "t": 5}, "label": 0} for i in range(30)]
    rows.append({"context": {"t": 5, "k": 0}, "label": 1})
    a = folds(rows, 17)
    assert set(a) == set(range(5))
    assert a[0] == a[-1]
    assert (folds([dict(r, label=3) for r in rows], 17) == a).all()


def test_risk_summary_is_invariant_to_reordering_of_tuples():
    torch = pytest.importorskip("torch")
    from akasha_model.refeed import evidence_features

    options = torch.cartesian_prod(*[torch.arange(2)] * 5)
    scores = torch.randn(10, len(options))
    order = torch.randperm(len(options))
    x = evidence_features(scores, options)
    assert x.shape == (10, 6)
    torch.testing.assert_close(x, evidence_features(scores[:, order], options[order]))
    assert (x[:, 4] >= x[:, 1] - 1e-6).all()


def test_extracts_novel_operator_between_known_phrases_only():
    pytest.importorskip("torch")
    from akasha_model.refeed import split_change

    vocab = {"paid", "invoice paid", "unverified", "still unverified"}
    clause = "invoice paid subject to still unverified"
    assert split_change(clause, vocab) == ("invoice paid", "subject to", "still unverified")
    assert split_change("invoice paid", vocab) == ("invoice paid", "", "invoice paid")
    assert not split_change("paid now", vocab)[1]
