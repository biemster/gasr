CC       ?= cc
ENGINE   ?= conch

CFLAGS   ?= -O3 -fno-math-errno -ffp-contract=fast -pthread -std=c11 -Wall -Wextra -Werror=implicit-function-declaration -fPIC
CPPFLAGS ?= -Isrc
LDFLAGS  ?=

ifeq ($(ENGINE),conch)
  ENGINE_SRC := src/engine_conch.c
  LDLIBS     ?= -lm
  LDFLAGS    += -pthread
else ifeq ($(ENGINE),tflite)
  ENGINE_SRC := src/engine_tflite.c
  LDLIBS     ?= -ltensorflowlite_c -lm
  ifdef TFLITE_PREFIX
    TFLITE_ABS := $(abspath $(TFLITE_PREFIX))
    CPPFLAGS += -I$(TFLITE_ABS)/include
    LDFLAGS  += -L$(TFLITE_ABS)/lib -L$(TFLITE_ABS) \
                -Wl,-rpath,$(TFLITE_ABS)/lib -Wl,-rpath,$(TFLITE_ABS)
  endif
else
  $(error Unsupported ENGINE=$(ENGINE); use conch or tflite)
endif

SRCS := src/dsp.c src/vocab.c src/beam.c $(ENGINE_SRC) src/conch.c src/main.c
OBJS := $(SRCS:src/%.c=build/$(ENGINE)/%.o)
BIN  := gasr

.PHONY: all clean asan

all: $(BIN)

$(BIN): $(OBJS)
	$(CC) $(CFLAGS) $(OBJS) $(LDFLAGS) $(LDLIBS) -o $@

build/$(ENGINE)/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

asan: CFLAGS = -O1 -g -std=c11 -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer
asan: LDFLAGS += -fsanitize=address,undefined
asan: clean $(BIN)

clean:
	rm -rf build $(BIN)
