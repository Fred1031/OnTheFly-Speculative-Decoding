# Model pairs used in the paper. Source this file and call: set_model <name>
# Sets: draft, target, spec (speculative script), base (autoregressive baseline script).
set_model() {
    case "$1" in
        vicuna-7b)  family=vicuna;     draft=yuhuili/EAGLE-Vicuna-7B-v1.3;      target=lmsys/Vicuna-7B-v1.3 ;;
        llama2-7b)  family=llama2chat; draft=yuhuili/EAGLE-llama2-chat-7B;      target=meta-llama/Llama-2-7b-chat-hf ;;
        llama2-13b) family=llama2chat; draft=yuhuili/EAGLE-llama2-chat-13B;     target=meta-llama/Llama-2-13b-chat-hf ;;
        llama2-70b) family=llama2chat; draft=yuhuili/EAGLE-llama2-chat-70B;     target=meta-llama/Llama-2-70b-chat-hf ;;
        llama3-8b)  family=llama3chat; draft=yuhuili/EAGLE-LLaMA3-Instruct-8B;  target=meta-llama/Meta-Llama-3-8B-Instruct ;;
        llama3-70b) family=llama3chat; draft=yuhuili/EAGLE-LLaMA3-Instruct-70B; target=meta-llama/Meta-Llama-3-70B-Instruct ;;
        *)
            echo "unknown model '$1'; choose one of: vicuna-7b llama2-7b llama2-13b llama2-70b llama3-8b llama3-70b" >&2
            return 1 ;;
    esac
    spec=eagle.evaluation.gen_ea_answer_$family
    base=eagle.evaluation.gen_baseline_answer_$family
}
