// Parity tool for Whittle models: dump every position's logits for a list of token ids, or print a
// greedy continuation as ids, so the output can be compared with another implementation's.
//
//   llama-whittle-logits -m model.gguf --ids 1,2,3 --dump logits.f32 [-ngl N] [--step]
//   llama-whittle-logits -m model.gguf --ids 1,2,3 -n 64 --greedy-ids [-ngl N]
//   llama-whittle-logits -m model.gguf -p "text" --tokenize          prints the prompt's ids
//
// --step decodes the prompt a token at a time instead of as one batch.
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// Ids separated by commas or spaces; false on anything else (a character strtol cannot start a number at).
static bool parse_ids(const char * s, std::vector<llama_token> & out) {
    while (*s == ',' || *s == ' ') {
        s++;
    }
    while (*s) {
        char * end = nullptr;
        const long v = strtol(s, &end, 10);
        if (end == s) {
            return false;
        }
        out.push_back((llama_token) v);
        s = end;
        while (*s == ',' || *s == ' ') {
            s++;
        }
    }
    return true;
}

int main(int argc, char ** argv) {
    const char * model_path = nullptr, * ids_s = nullptr, * dump = nullptr, * prompt = nullptr;
    int n_new = 0, ngl = 0, n_ctx = 8192, threads = 0;
    bool greedy = false, step = false, tokenize = false;
    for (int i = 1; i < argc; i++) {
        const char * a = argv[i], * v = i + 1 < argc ? argv[i + 1] : nullptr;
        if      (!strcmp(a, "-m")     && v) { model_path = v; i++; }
        else if (!strcmp(a, "--ids")  && v) { ids_s = v; i++; }
        else if (!strcmp(a, "-p")     && v) { prompt = v; i++; }
        else if (!strcmp(a, "--dump") && v) { dump = v; i++; }
        else if (!strcmp(a, "-n")     && v) { n_new = atoi(v); i++; }
        else if (!strcmp(a, "-ngl")   && v) { ngl = atoi(v); i++; }
        else if (!strcmp(a, "-c")     && v) { n_ctx = atoi(v); i++; }
        else if (!strcmp(a, "-t")     && v) { threads = atoi(v); i++; }
        else if (!strcmp(a, "--greedy-ids")) { greedy = true; }
        else if (!strcmp(a, "--step"))       { step = true; }
        else if (!strcmp(a, "--tokenize"))   { tokenize = true; }
        else { fprintf(stderr, "unknown argument %s\n", a); return 2; }
    }
    if (!model_path || (!ids_s && !prompt)) {
        fprintf(stderr, "usage: %s -m model.gguf (--ids a,b,c | -p text) [--dump f.f32] [-n N --greedy-ids] [--tokenize] [-ngl N] [--step]\n", argv[0]);
        return 2;
    }

    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_WARN) {
            fputs(text, stderr);
        }
    }, nullptr);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) {
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> ids;
    if (prompt) {
        const int n = -llama_tokenize(vocab, prompt, (int) strlen(prompt), nullptr, 0, false, true);
        ids.resize(n);
        llama_tokenize(vocab, prompt, (int) strlen(prompt), ids.data(), n, false, true);
    } else {
        if (!parse_ids(ids_s, ids)) {
            fprintf(stderr, "--ids: token ids separated by commas or spaces\n");
            return 2;
        }
    }
    if (tokenize) {
        for (size_t i = 0; i < ids.size(); i++) {
            printf("%s%d", i ? "," : "", ids[i]);
        }
        printf("\n");
        return 0;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx   = n_ctx;
    cp.n_batch = cp.n_ubatch = step ? 1 : (uint32_t) ids.size();
    if (threads > 0) {
        cp.n_threads = cp.n_threads_batch = threads;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        return 1;
    }

    std::vector<float> all;
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    const int n_chunk = step ? 1 : (int) ids.size();
    for (int p0 = 0; p0 < (int) ids.size(); p0 += n_chunk) {
        llama_batch_ext_clear(batch);
        int n_tokens = 0;
        for (int p = p0; p < p0 + n_chunk && p < (int) ids.size(); p++, n_tokens++) {
            const int32_t k = llama_batch_ext_add_token(batch, 0, ids[p]);
            const llama_pos pos = p;
            if (k < 0) {
                fprintf(stderr, "batch add failed (%d)\n", k);
                return 1;
            }
            llama_batch_ext_set_pos(batch, k, &pos);
            llama_batch_ext_set_output_logits(batch, k, dump != nullptr || p == (int) ids.size() - 1);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
            fprintf(stderr, "decode failed\n");
            return 1;
        }
        if (dump) {
            for (int k = 0; k < n_tokens; k++) {
                const float * l = llama_get_logits_ith(ctx, k);
                all.insert(all.end(), l, l + n_vocab);
            }
        }
    }
    if (dump) {
        FILE * f = fopen(dump, "wb");
        fwrite(all.data(), sizeof(float), all.size(), f);
        fclose(f);
        fprintf(stderr, "wrote %zu x %d logits to %s\n", ids.size(), n_vocab, dump);
    }
    if (greedy && n_new > 0) {
        int pos = (int) ids.size();
        for (int i = 0; i < n_new; i++) {
            const float * l = llama_get_logits_ith(ctx, -1);
            llama_token best = 0;
            for (int t = 1; t < n_vocab; t++) {
                if (l[t] > l[best]) {
                    best = t;
                }
            }
            printf("%s%d", i ? "," : "", best);
            fflush(stdout);
            llama_batch_ext_clear(batch);
            const int32_t k = llama_batch_ext_add_token(batch, 0, best);
            const llama_pos p = pos++;
            llama_batch_ext_set_pos(batch, k, &p);
            llama_batch_ext_set_output_logits(batch, k, true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
                fprintf(stderr, "decode failed\n");
                return 1;
            }
        }
        printf("\n");
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
