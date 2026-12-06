# Target/draft model pairs of the standard speculative decoding experiments.
# Source this file and call: set_pair <name>   (sets $target and $draft)
set_pair() {
    case "$1" in
        llama2-70b-7b)   target=meta-llama/Llama-2-70b-chat-hf; draft=meta-llama/Llama-2-7b-chat-hf ;;
        llama2-70b-13b)  target=meta-llama/Llama-2-70b-chat-hf; draft=meta-llama/Llama-2-13b-chat-hf ;;
        bloom-7b1-560m)  target=bigscience/bloom-7b1;           draft=bigscience/bloom-560m ;;
        bloom-7b1-1b1)   target=bigscience/bloom-7b1;           draft=bigscience/bloom-1b1 ;;
        opt-13b-125m)    target=facebook/opt-13b;               draft=facebook/opt-125m ;;
        dolly-12b-3b)    target=databricks/dolly-v2-12b;        draft=databricks/dolly-v2-3b ;;
        qwen2.5-7b-0.5b) target=Qwen/Qwen2.5-7B-Instruct;       draft=Qwen/Qwen2.5-0.5B-Instruct ;;
        *)
            echo "unknown pair '$1'; choose one of: llama2-70b-7b llama2-70b-13b bloom-7b1-560m bloom-7b1-1b1 opt-13b-125m dolly-12b-3b qwen2.5-7b-0.5b" >&2
            return 1 ;;
    esac
}
