// regression test for tokenizer pre-type mapping in llama_vocab::impl::load:
// builds a minimal vocab-only GGUF with a given tokenizer.ggml.pre value and
// checks that the model loads and tokenizes with the expected behavior
//
// the qwen4 case is the regression: the fork used to reject
// tokenizer.ggml.pre = qwen4 with "unknown pre-tokenizer type", failing
// model load for Qwen4 GGUFs

#include "llama.h"

#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#define REQUIRE(x) do {                                                        \
    if (!(x)) {                                                                 \
        fprintf(stderr, "%s:%d: REQUIRE(%s) failed\n", __FILE__, __LINE__, #x); \
        std::abort();                                                           \
    }                                                                           \
} while (0)

// write a minimal vocab-only GGUF with the given pre-tokenizer type;
// "hello" is a whole vocab entry, "h e" / "l l" are merge rules for the
// characters of "hello"
static void write_vocab_gguf(const std::string & path, const std::string & pre) {
    const char * tokens[] = {
        "<unk>", "<s>", "</s>",
        "hello",
        "he", "ll", "o",
        "h", "e", "l",
    };
    const char * merges[] = { "h e", "l l" };

    struct gguf_context * ctx = gguf_init_empty();

    gguf_set_val_str(ctx, "general.architecture", "llama");
    gguf_set_val_str(ctx, "general.name", "test-vocab-pre-types");

    gguf_set_val_str(ctx, "tokenizer.ggml.model", "gpt2");
    if (!pre.empty()) {
        gguf_set_val_str(ctx, "tokenizer.ggml.pre", pre.c_str());
    }

    gguf_set_arr_str(ctx, "tokenizer.ggml.tokens", tokens, sizeof(tokens) / sizeof(tokens[0]));
    gguf_set_arr_str(ctx, "tokenizer.ggml.merges", merges, sizeof(merges) / sizeof(merges[0]));

    REQUIRE(gguf_write_to_file(ctx, path.c_str(), /*only_meta =*/ true));

    gguf_free(ctx);
}

struct tokenized {
    std::vector<llama_token> tokens;
    std::string text;
};

// load the vocab-only GGUF and tokenize "hello"; aborts on failure
static tokenized load_and_tokenize(const std::string & path) {
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;

    llama_model * model = llama_model_load_from_file(path.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "failed to load vocab-only GGUF: %s\n", path.c_str());
        std::abort();
    }

    REQUIRE(llama_vocab_type(llama_model_get_vocab(model)) == LLAMA_VOCAB_TYPE_BPE);

    const llama_vocab * vocab = llama_model_get_vocab(model);

    tokenized res;
    res.tokens.resize(16);
    const std::string input = "hello";
    const int32_t n = llama_tokenize(
            vocab,
            input.c_str(), (int32_t) input.size(),
            res.tokens.data(), res.tokens.size(),
            /*add_special =*/ false, /*parse_special =*/ false);
    REQUIRE(n > 0);
    res.tokens.resize(n);

    res.text.resize(64, '\0');
    const int32_t n_out = llama_detokenize(
            vocab, res.tokens.data(), res.tokens.size(),
            &res.text[0], res.text.size(), /*remove_special =*/ false, /*unparse_special =*/ false);
    REQUIRE(n_out > 0);
    res.text.resize(n_out);

    llama_model_free(model);

    return res;
}

int main() {
    llama_backend_init();

    const std::string path =
        (std::filesystem::temp_directory_path() / "test-vocab-pre-types.gguf").string();

    // qwen4: maps to the QWEN35 pre-type with ignore_merges, so the whole
    // pre-token "hello", being a vocab entry, becomes a single token
    {
        write_vocab_gguf(path, "qwen4");
        tokenized res = load_and_tokenize(path);

        REQUIRE(res.tokens.size() == 1);
        REQUIRE(res.text == "hello");

        printf("test-vocab-pre-types: qwen4 ok\n");
    }

    // control: qwen35 shares the pre-type but not ignore_merges, so "hello"
    // is merged down through the char rules instead
    {
        write_vocab_gguf(path, "qwen35");
        tokenized res = load_and_tokenize(path);

        REQUIRE(res.tokens.size() == 3);
        REQUIRE(res.text == "hello");

        printf("test-vocab-pre-types: qwen35 ok\n");
    }

    std::filesystem::remove(path);

    llama_backend_free();

    return 0;
}