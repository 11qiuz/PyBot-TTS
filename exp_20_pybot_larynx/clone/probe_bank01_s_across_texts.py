"""/s/ identity on the two existing BANK-01 evaluation sets, using their locked corrections."""
import numpy as np

from exp_20_pybot_larynx.clone import probe_audible_bank_residual as bank
from exp_20_pybot_larynx.clone.probe_bank01_phone_identity import OUT, feature, measure, position
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2


def summarize(rows):
    by_cell = {}
    for tag in rows[0]["axis"]:
        axes = np.array([r["axis"][tag] for r in rows])
        by_cell[tag] = dict(n=len(axes), mean=float(axes.mean()), above_midpoint=int((axes > .5).sum()),
                            quantiles=np.quantile(axes, [.1,.5,.9]).tolist())
    return by_cell


def main():
    # The independent natural centers and their held-out positive controls are from the sibling probe.
    reference = bank.load_json(OUT / "phone_identity.json")
    center = np.array(reference["s_centers"])
    seen = set(reference["gallery_ids"] + reference["positive_control_ids"])
    sources = {s: bank.AcousticKnowledgeEnStage10.load(bank.MATCHED / f"bank_{s}.npz") for s in bank.READERS}
    studio = bank.PhoneCapture()
    train, _, _ = bank.splits()
    table = bank.fit(studio, sources, train)
    all_tests = {}
    for dirname, anchors in (
        ("audible_bank_residual", {"bdl": "bdl", "rms": "rms"}),
        ("audible_bank_transfer", {"bdl": "bdl", "rms": "bdl"}),
    ):
        texts = bank.load_json(bank.SAMPLES / dirname / "metrics.json")
        ids = {row["sentence"] for row in texts}
        assert len(ids) == 20 and ids.isdisjoint(seen)
        seen.update(ids)
        rows = []
        for item in texts:
            if not any(p["ipa"] == "s" for p in plan_en_v2(item["text"])["phones"]):
                continue
            canonical, _, controls = bank.capture_banks(studio, item, sources)
            perf, opts, _, spans = canonical["bdl"]
            tokens = [("s", sp.start, sp.end) for sp in spans if sp.phone == "s" and sp.end - sp.start >= 8]
            if not tokens:
                continue
            values = {}
            for source, target in controls:
                base = controls[source, target]
                for mode in ("base", "new"):
                    tag = f"{mode}_{source}bank_{target}target"
                    if mode == "new" and source == anchors[target]:
                        values[tag] = values[tag.replace("new_", "base_")]
                        continue
                    pred = bank.correct(base, spans, table, source, target, mode, anchors[target])
                    wave = bank.synthesize_larynx_v2(bank.lock_shape(perf, pred), **opts)
                    x = feature(measure(wave, tokens)["s"], "shape")
                    values[tag] = position(x[None], center[None])
            rows.append(dict(text=item["text"], sentence=item["sentence"], n_s=len(tokens), axis=values))
        all_tests[dirname] = rows
    pooled = [r for rows in all_tests.values() for r in rows]
    other = [r for r in pooled if r["sentence"] != "b0303"]
    bank.write_json(OUT / "s_across_texts.json", dict(
        method="Subset of each frozen evaluation list containing a synthesis-plan /s/ lasting at least 8 5-ms frames. The predictor and fixed carrier follow their original BANK-01 code. One mean spectrum per text and source-target cell. Independent 120-text human phone centers. All results describe the production phone time; the /s/ question was selected after inspecting b0303. The remaining utterances have no listener labels.",
        by_cell=summarize(pooled), except_discovery=summarize(other), by_batch=all_tests))


if __name__ == "__main__":
    main()
