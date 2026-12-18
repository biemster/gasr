#include "vocab.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char* key;
    const char* val;
} punct_kv_t;

static const punct_kv_t k_punct_map[] = {
    { "\xe2\x96\x81{period}", "." },
    { "\xe2\x96\x81{comma}", "," },
    { "\xe2\x96\x81{question-mark}", "?" },
    { "\xe2\x96\x81{exclamation-point}", "!" },
    { "\xe2\x96\x81{exclamation-mark}", "!" },
    { "\xe2\x96\x81{colon}", ":" },
    { "\xe2\x96\x81{semicolon}", ";" },
    { "\xe2\x96\x81{ellipsis}", "..." },
    { "\xe2\x96\x81{hyphen}", "-" },
    { "\xe2\x96\x81{dash}", " -" },
    { "\xe2\x96\x81{new-line}", "\n" },
    { "\xe2\x96\x81{new-paragraph}", "\n\n" },
};

int conch_vocab_load(conch_vocab_t* v, const char* vocab_bin_path) {
    memset(v, 0, sizeof(*v));
    FILE* f = fopen(vocab_bin_path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long fsz = ftell(f);
    if (fsz < 16 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return -1; }

    uint8_t* blob = (uint8_t*)malloc((size_t)fsz);
    if (!blob) { fclose(f); return -1; }
    if (fread(blob, 1, (size_t)fsz, f) != (size_t)fsz) { free(blob); fclose(f); return -1; }
    fclose(f);

    if (memcmp(blob, "CNCHVOC1", 8) != 0) {
        free(blob);
        return -1;
    }

    uint32_t count = 0;
    memcpy(&count, blob + 8, 4);
    size_t hdr_bytes = 12ULL + ((size_t)count + 1ULL) * 4ULL;
    if (count == 0 || hdr_bytes > (size_t)fsz) {
        free(blob);
        return -1;
    }

    v->raw_blob = blob;
    v->count = count;
    v->offsets = (uint32_t*)(blob + 12);
    v->pool = (char*)(blob + hdr_bytes);
    if ((size_t)v->offsets[count] > (size_t)fsz - hdr_bytes) {
        conch_vocab_free(v);
        return -1;
    }
    return 0;
}

void conch_vocab_free(conch_vocab_t* v) {
    free(v->raw_blob);
    memset(v, 0, sizeof(*v));
}

const char* conch_vocab_sym(const conch_vocab_t* v, int32_t id) {
    if (id < 0 || (uint32_t)id >= v->count) return "";
    return v->pool + v->offsets[id];
}

static bool is_special_tag(const char* s, size_t len) {
    return len >= 2 && s[0] == '<' && s[len - 1] == '>';
}

static const char* lookup_punct(const char* sym) {
    size_t n = sizeof(k_punct_map) / sizeof(k_punct_map[0]);
    for (size_t i = 0; i < n; i++) {
        if (strcmp(sym, k_punct_map[i].key) == 0) return k_punct_map[i].val;
    }
    return NULL;
}

static size_t append_piece(char* out, size_t w, size_t cap, const char* s, bool replace_sp) {
    for (size_t i = 0; s[i] != '\0'; ) {
        if (replace_sp &&
            (uint8_t)s[i] == 0xe2 &&
            (uint8_t)s[i + 1] == 0x96 &&
            (uint8_t)s[i + 2] == 0x81) {
            if (w + 1 < cap) out[w++] = ' ';
            i += 3;
        } else {
            if (w + 1 < cap) out[w++] = s[i];
            i++;
        }
    }
    return w;
}

size_t conch_vocab_decode(const conch_vocab_t* v,
                          const int32_t* ids,
                          int n_ids,
                          bool keep_specials,
                          bool spoken_punct,
                          char* out,
                          size_t out_cap) {
    if (!out || out_cap == 0) return 0;
    size_t w = 0;
    for (int i = 0; i < n_ids; i++) {
        const char* sym = conch_vocab_sym(v, ids[i]);
        size_t slen = strlen(sym);
        if (!keep_specials && is_special_tag(sym, slen)) continue;
        if (spoken_punct) {
            const char* pm = lookup_punct(sym);
            if (pm) {
                w = append_piece(out, w, out_cap, pm, false);
                continue;
            }
        }
        w = append_piece(out, w, out_cap, sym, true);
    }
    out[w] = '\0';

    if (spoken_punct && w > 0) {
        size_t rw = 0;
        for (size_t r = 0; r < w; r++) {
            char c = out[r];
            if (c == '.' || c == ',' || c == '?' || c == '!' || c == ':' || c == ';') {
                while (rw > 0 && isspace((unsigned char)out[rw - 1])) rw--;
            }
            out[rw++] = c;
        }
        w = rw;
        out[w] = '\0';
    }

    size_t start = 0;
    while (start < w && isspace((unsigned char)out[start])) start++;
    size_t end = w;
    while (end > start && isspace((unsigned char)out[end - 1])) end--;
    if (start > 0 && end > start) memmove(out, out + start, end - start);
    w = end - start;
    out[w] = '\0';
    return w;
}

bool conch_vocab_is_special(const conch_vocab_t* v, int32_t id) {
    if (id <= 4) return true;
    const char* s = conch_vocab_sym(v, id);
    size_t len = strlen(s);
    return len == 0 || is_special_tag(s, len);
}

bool conch_vocab_is_spoken_punct(const conch_vocab_t* v, int32_t id) {
    return lookup_punct(conch_vocab_sym(v, id)) != NULL;
}

bool conch_vocab_is_word_start(const conch_vocab_t* v, int32_t id, bool spoken_punct) {
    if (conch_vocab_is_special(v, id)) return false;
    const char* s = conch_vocab_sym(v, id);
    if (spoken_punct && lookup_punct(s) != NULL) return false;
    return (uint8_t)s[0] == 0xe2 && (uint8_t)s[1] == 0x96 && (uint8_t)s[2] == 0x81;
}

int conch_vocab_segment_words(const conch_vocab_t* v,
                              const int32_t* ids,
                              const int32_t* frames,
                              int n_ids,
                              bool spoken_punct,
                              bool is_flush,
                              conch_word_t* out_words,
                              int max_words) {
    if (!v || !ids || !out_words || max_words <= 0) return 0;
    int nw = 0;
    for (int i = 0; i < n_ids; i++) {
        int32_t id = ids[i];
        if (conch_vocab_is_special(v, id)) continue;
        const char* sym = conch_vocab_sym(v, id);
        const char* pm = spoken_punct ? lookup_punct(sym) : NULL;
        int32_t frm = frames ? frames[i] : 0;

        if (pm != NULL) {
            if (strcmp(pm, "\n") == 0 || strcmp(pm, "\n\n") == 0) continue;
            const char* p = pm;
            while (*p && isspace((unsigned char)*p)) p++;
            if (!*p) continue;
            if (nw == 0 || isspace((unsigned char)pm[0])) {
                if (nw > 0 && out_words[nw - 1].text[0] == '\0') nw--;
                else if (nw > 0) out_words[nw - 1].complete = true;
                if (nw >= max_words) break;
                memset(&out_words[nw], 0, sizeof(conch_word_t));
                out_words[nw].start_tok = i;
                out_words[nw].end_tok = i;
                out_words[nw].start_frame = frm;
                out_words[nw].end_frame = frm;
                snprintf(out_words[nw].text, sizeof(out_words[nw].text), "%s", p);
                nw++;
            } else {
                conch_word_t* cw = &out_words[nw - 1];
                size_t nl = append_piece(cw->text, strlen(cw->text), sizeof(cw->text), pm, false);
                cw->text[nl] = '\0';
                while (nl > 0 && isspace((unsigned char)cw->text[nl - 1])) cw->text[--nl] = '\0';
                cw->end_tok = i;
                cw->end_frame = frm;
            }
            continue;
        }

        bool starts_new = ((uint8_t)sym[0] == 0xe2 && (uint8_t)sym[1] == 0x96 && (uint8_t)sym[2] == 0x81);
        if (starts_new || nw == 0) {
            if (nw > 0 && out_words[nw - 1].text[0] == '\0') nw--;
            else if (nw > 0) out_words[nw - 1].complete = true;
            if (nw >= max_words) break;
            memset(&out_words[nw], 0, sizeof(conch_word_t));
            out_words[nw].start_tok = i;
            out_words[nw].end_tok = i;
            out_words[nw].start_frame = frm;
            out_words[nw].end_frame = frm;
            const char* src = starts_new ? (sym + 3) : sym;
            size_t nl = append_piece(out_words[nw].text, 0, sizeof(out_words[nw].text), src, true);
            out_words[nw].text[nl] = '\0';
            size_t st = 0;
            while (st < nl && isspace((unsigned char)out_words[nw].text[st])) st++;
            if (st > 0) { memmove(out_words[nw].text, out_words[nw].text + st, nl - st + 1); nl -= st; }
            while (nl > 0 && isspace((unsigned char)out_words[nw].text[nl - 1])) out_words[nw].text[--nl] = '\0';
            nw++;
        } else {
            conch_word_t* cw = &out_words[nw - 1];
            size_t nl = append_piece(cw->text, strlen(cw->text), sizeof(cw->text), sym, true);
            cw->text[nl] = '\0';
            while (nl > 0 && isspace((unsigned char)cw->text[nl - 1])) cw->text[--nl] = '\0';
            cw->end_tok = i;
            cw->end_frame = frm;
        }
    }
    while (nw > 0 && out_words[nw - 1].text[0] == '\0') nw--;
    if (nw > 0 && is_flush) out_words[nw - 1].complete = true;
    return nw;
}
