"""Register the winning original BF16 procedure after complete external comparisons."""

import json
from final_eval import ROOT, RESULT, RUN, encoded, identity, publish
from source_scores import measure


def main():
    development = json.loads((RESULT / "development_comparison.json").read_bytes())
    name = development["selected_bf16_candidate"]
    candidate = development["candidates"][name]
    local = RUN.parent / "local_gguf"
    quant = measure(local / "public-dev/predictions.jsonl", local / "public-long/predictions.jsonl")
    encoder = json.loads((RESULT / "encoder-direct-three-sources.json").read_bytes())
    publish(RESULT / "backend_comparison.json", encoded({
        "original_bf16":candidate, "original_bf16_name":name, "local_q4":quant, "encoder_direct":encoder}))
    if max(encoder["mean_source_macro_f1"], quant["mean_source_macro_f1"]) > candidate["mean_source_macro_f1"] + .005:
        raise ValueError("An alternative backend exceeded the BF16 method outside the tolerance")
    code = ["apply_method", "budgeted_judge", "cascade", "compare_development", "confirm_selected",
            "context_budget", "fallback", "fewshot", "final_eval", "invariance", "local_gguf", "long_panel",
            "native_tunnel", "public_panel", "register_bf16",
            "resident", "resident_judge", "score_external", "source_scores", "ssh_judge", "ssh_transport",
            "transport_batches", "vote"]
    evidence = ["backend_comparison.json", "base_model_verification.json", "development_comparison.json",
                "external_context_check.json", "external_token_parity.json", "long_panel_audit.json", "protocol.md",
                "published_base_comparison.json", "selection.md", "server_runtime.json"]
    files = ["scripts/general_nli/" + module + ".py" for module in code]
    files += ["results/general_nli/" + path for path in evidence]
    files += ["configs/methods/nli.json", "configs/server_ssh_known_hosts",
              "outputs/general_nli/public_panel/manifest.json", "outputs/general_nli/long_public/manifest.json",
              "outputs/general_nli/local_gguf/method.json", "outputs/general_nli/local_gguf/public-dev/report.json",
              "outputs/general_nli/local_gguf/public-long/report.json"]
    tokenizer = RUN.parent / "backend/tokenizer"
    assets = json.loads((tokenizer / "verified_assets.json").read_bytes())
    files += [(tokenizer / path).relative_to(ROOT).as_posix()
              for path in [*assets, "verified_assets.json", "verified_download.json"]]
    weights = json.loads((RESULT / "base_model_verification.json").read_bytes())
    spec = {"name":name, "model":{"id":weights["model_id"], "dtype":"bfloat16", "adapters":[],
            "weight_manifest_sha256":weights["record_sha256"]}, "inference":candidate["inference"],
            "external_evaluation":{"report":"results/general_nli/development_comparison.json",
                "backend_report":"results/general_nli/backend_comparison.json",
                "mean_source_macro_f1":candidate["mean_source_macro_f1"],
                "mean_source_accuracy":candidate["mean_source_accuracy"]}, "files":sorted(set(files))}
    publish(RESULT / "selected_candidate.json", encoded(spec))
    publish(RESULT / "selection.json", encoded(identity(spec)))
    print("Registered before qualification", name, "mean external source macro F1",
          candidate["mean_source_macro_f1"], flush=True)


if __name__ == "__main__":
    main()
