#ifndef CONCH_VOCAB_H
#define CONCH_VOCAB_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define CONCH_VOCAB_BLANK_ID 0
#define CONCH_VOCAB_BOS_ID   1
#define CONCH_VOCAB_EOS_ID   2
#define CONCH_VOCAB_SIZE     4096

typedef struct {
    uint32_t count;
    uint32_t* offsets;
    char* pool;
    uint8_t* raw_blob;
} conch_vocab_t;

int conch_vocab_load(conch_vocab_t* v, const char* vocab_bin_path);
void conch_vocab_free(conch_vocab_t* v);
const char* conch_vocab_sym(const conch_vocab_t* v, int32_t id);

/* Decodes token IDs into UTF-8 text; returns output byte length. */
size_t conch_vocab_decode(const conch_vocab_t* v,
                          const int32_t* ids,
                          int n_ids,
                          bool keep_specials,
                          bool spoken_punct,
                          char* out,
                          size_t out_cap);

typedef struct {
    char text[128];
    int32_t start_tok;
    int32_t end_tok;
    int32_t start_frame;
    int32_t end_frame;
    bool complete;
} conch_word_t;

bool conch_vocab_is_special(const conch_vocab_t* v, int32_t id);
bool conch_vocab_is_spoken_punct(const conch_vocab_t* v, int32_t id);
bool conch_vocab_is_word_start(const conch_vocab_t* v, int32_t id, bool spoken_punct);
int conch_vocab_segment_words(const conch_vocab_t* v,
                              const int32_t* ids,
                              const int32_t* frames,
                              int n_ids,
                              bool spoken_punct,
                              bool is_flush,
                              conch_word_t* out_words,
                              int max_words);

#endif
