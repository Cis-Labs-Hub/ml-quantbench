// ML-QuantBench GGUF scorer on libllama (llama.cpp b12864): teacher-forced log-probs with llama.cpp's own CUDA
// kernels, so results reflect what llama.cpp users run. Pre-tokenized input (the same token ids every checkpoint gets).
//
//   score MODEL.gguf IN.tsv OUT.tsv [n_ctx=8192] [n_batch=4096] [n_seq=16]
// IN.tsv lines:  id <TAB> start <TAB> mode <TAB> tok tok tok ...
//   mode s: for every position t >= max(start,1): log p(tok[t] | tok[<t]) and whether tok[t] is the argmax
//           -> id <TAB> n <TAB> lp lp lp ... <TAB> 0101...   (top-1 flags as a 0/1 string)
//   mode m: top-20 (token, logprob) of the next-token distribution after the last token
//           -> id <TAB> 20 <TAB> tok:lp tok:lp ...
//   mode v: vocabulary check: the piece of each given token id -> id <TAB> n <TAB> piece|piece|... (escaped)
// Several short sequences are packed into one llama_decode (distinct seq ids, memory cleared after each batch);
// a sequence longer than n_batch is decoded alone in n_batch chunks.
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <omp.h>

struct Seq {
    std::string id;
    int start = 0;
    char mode = 's';
    std::vector<llama_token> toks;
};

static bool parse_line(const std::string & line, Seq & s) {
    std::istringstream ss(line);
    std::string start, mode, toks;
    if (!std::getline(ss, s.id, '\t') || !std::getline(ss, start, '\t') || !std::getline(ss, mode, '\t')) return false;
    std::getline(ss, toks);
    s.start = std::atoi(start.c_str());
    s.mode = mode.empty() ? 's' : mode[0];
    std::istringstream ts(toks);
    long t;
    while (ts >> t) s.toks.push_back((llama_token) t);
    return !s.toks.empty();
}

// log-softmax pieces for one logits row: returns logsumexp, writes argmax
static double lse_argmax(const float * row, int n_vocab, int & argmax) {
    float mx = row[0];
    argmax = 0;
    for (int j = 1; j < n_vocab; j++) if (row[j] > mx) { mx = row[j]; argmax = j; }
    double sum = 0.0;
    for (int j = 0; j < n_vocab; j++) sum += std::exp((double) row[j] - mx);
    return mx + std::log(sum);
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s MODEL.gguf IN.tsv OUT.tsv [n_ctx] [n_batch] [n_seq]\n", argv[0]); return 1; }
    const int n_ctx = argc > 4 ? std::atoi(argv[4]) : 8192;
    const int n_batch = argc > 5 ? std::atoi(argv[5]) : 4096;
    const int n_seq = argc > 6 ? std::atoi(argv[6]) : 16;

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<Seq> seqs;
    {
        std::ifstream in(argv[2]);
        std::string line;
        while (std::getline(in, line)) { Seq s; if (parse_line(line, s)) seqs.push_back(std::move(s)); }
    }
    FILE * out = fopen(argv[3], "w");
    if (!out) { fprintf(stderr, "cannot write %s\n", argv[3]); return 1; }

    // vocabulary check needs no context
    bool any_model_work = false;
    for (auto & s : seqs) {
        if (s.mode != 'v') { any_model_work = true; continue; }
        fprintf(out, "%s\t%zu\t", s.id.c_str(), s.toks.size());
        for (size_t k = 0; k < s.toks.size(); k++) {
            char buf[256];
            int n = llama_token_to_piece(vocab, s.toks[k], buf, sizeof(buf), 0, true);
            std::string p = n > 0 ? std::string(buf, n) : std::string();
            std::string e;
            for (unsigned char c : p) {
                // escape everything outside printable ASCII: pieces can be partial UTF-8 sequences
                if (c == '\\' || c == '|' || c < 32 || c >= 127) { char h[8]; snprintf(h, sizeof h, "\\x%02x", c); e += h; }
                else e += (char) c;
            }
            fprintf(out, "%s%s", k ? "|" : "", e.c_str());
        }
        fprintf(out, "\n");
    }
    if (!any_model_work) { fclose(out); return 0; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = n_batch;
    cp.n_ubatch = n_batch;
    cp.n_seq_max = n_seq;
    cp.kv_unified = true;  // one KV pool shared by the packed sequences (otherwise each gets n_ctx / n_seq)
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }
    llama_memory_t mem = llama_get_memory(ctx);
    fprintf(stderr, "[score] n_vocab=%d n_ctx=%d n_batch=%d n_seq=%d seqs=%zu\n", n_vocab, n_ctx, n_batch, n_seq, seqs.size());

    llama_batch batch = llama_batch_init(n_batch, 0, 1);
    size_t i = 0, done = 0;
    std::vector<double> lse_buf;
    while (i < seqs.size()) {
        if (seqs[i].mode == 'v') { i++; continue; }
        // pack sequences [i, j) into one batch; a sequence longer than n_batch goes alone (chunked)
        size_t j = i;
        int used = 0;
        while (j < seqs.size() && (int) (j - i) < n_seq) {
            if (seqs[j].mode == 'v') { j++; continue; }
            int L = (int) seqs[j].toks.size();
            if (L > n_ctx) L = n_ctx;
            if (j > i && used + L > n_batch) break;
            used += L;
            j++;
            if (used >= n_batch) break;
        }
        llama_memory_clear(mem, true);
        // per packed sequence: where its logits live (batch index per position) for the final chunk only
        struct Where { size_t s; int seq_id; int first_pos; int first_idx; int n; };
        std::vector<Where> where;
        std::vector<std::vector<float>> long_rows;  // logits rows kept from earlier chunks of a long sequence
        bool single_long = (j - i == 1) && (int) std::min<size_t>(seqs[i].toks.size(), n_ctx) > n_batch;
        if (!single_long) {
            batch.n_tokens = 0;
            int sid = 0;
            for (size_t k = i; k < j; k++) {
                if (seqs[k].mode == 'v') continue;
                const Seq & s = seqs[k];
                int L = (int) std::min<size_t>(s.toks.size(), n_ctx);
                where.push_back({k, sid, 0, batch.n_tokens, L});
                for (int t = 0; t < L; t++) {
                    int b = batch.n_tokens++;
                    batch.token[b] = s.toks[t];
                    batch.pos[b] = t;
                    batch.n_seq_id[b] = 1;
                    batch.seq_id[b][0] = sid;
                    batch.logits[b] = (s.mode == 's') ? (t >= std::max(s.start, 1) - 1 && t < L - 1) : (t == L - 1);
                }
                sid++;
            }
            if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed at seq %zu\n", i); return 2; }
        }
        // handle each packed sequence (or the single long one)
        for (size_t k = i; k < j; k++) {
            const Seq & s = seqs[k];
            if (s.mode == 'v') continue;
            int L = (int) std::min<size_t>(s.toks.size(), n_ctx);
            int first = std::max(s.start, 1);
            if (s.mode == 's') {
                std::vector<float> lps;
                std::string top1;
                std::vector<const float *> rows;
                std::vector<int> tgts;
                auto emit_row = [&](const float * row, int t) {  // row = logits after position t-1, target tok[t]
                    rows.push_back(row);
                    tgts.push_back(t);
                };
                auto flush_rows = [&]() {  // threaded log-softmax over the collected rows (valid until next decode)
                    size_t n0 = lps.size(), m = rows.size();
                    lps.resize(n0 + m);
                    top1.resize(n0 + m);
                    #pragma omp parallel for schedule(static)
                    for (long q = 0; q < (long) m; q++) {
                        int am;
                        double lse = lse_argmax(rows[q], n_vocab, am);
                        lps[n0 + q] = (float) (rows[q][s.toks[tgts[q]]] - lse);
                        top1[n0 + q] = am == s.toks[tgts[q]] ? '1' : '0';
                    }
                    rows.clear();
                    tgts.clear();
                };
                if (single_long) {
                    for (int c0 = 0; c0 < L; c0 += n_batch) {
                        int c1 = std::min(L, c0 + n_batch);
                        batch.n_tokens = 0;
                        for (int t = c0; t < c1; t++) {
                            int b = batch.n_tokens++;
                            batch.token[b] = s.toks[t]; batch.pos[b] = t; batch.n_seq_id[b] = 1; batch.seq_id[b][0] = 0;
                            batch.logits[b] = (t >= first - 1 && t < L - 1);
                        }
                        if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed (long) %s\n", s.id.c_str()); return 2; }
                        for (int t = c0; t < c1; t++)
                            if (t >= first - 1 && t < L - 1) emit_row(llama_get_logits_ith(ctx, t - c0), t + 1);
                        flush_rows();
                    }
                } else {
                    const Where & w = *std::find_if(where.begin(), where.end(), [&](const Where & x) { return x.s == k; });
                    for (int t = first - 1; t < L - 1; t++) emit_row(llama_get_logits_ith(ctx, w.first_idx + t), t + 1);
                    flush_rows();
                }
                fprintf(out, "%s\t%zu\t", s.id.c_str(), lps.size());
                for (size_t q = 0; q < lps.size(); q++) fprintf(out, "%s%.6f", q ? " " : "", lps[q]);
                fprintf(out, "\t%s\n", top1.c_str());
            } else {  // 'm'
                const float * row;
                if (single_long) {
                    fprintf(stderr, "mc sequence longer than n_batch: %s\n", s.id.c_str()); return 2;
                }
                const Where & w = *std::find_if(where.begin(), where.end(), [&](const Where & x) { return x.s == k; });
                row = llama_get_logits_ith(ctx, w.first_idx + L - 1);
                int am;
                double lse = lse_argmax(row, n_vocab, am);
                std::vector<int> idx(n_vocab);
                for (int v = 0; v < n_vocab; v++) idx[v] = v;
                std::partial_sort(idx.begin(), idx.begin() + 20, idx.end(), [&](int a, int b) { return row[a] > row[b]; });
                fprintf(out, "%s\t20\t", s.id.c_str());
                for (int q = 0; q < 20; q++) fprintf(out, "%s%d:%.6f", q ? " " : "", idx[q], row[idx[q]] - lse);
                fprintf(out, "\n");
            }
            done++;
        }
        if (done % 200 < (j - i)) { fprintf(stderr, "[score] %zu/%zu\n", done, seqs.size()); fflush(out); }
        i = j;
    }
    fclose(out);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    fprintf(stderr, "[score] done %zu\n", done);
    return 0;
}
