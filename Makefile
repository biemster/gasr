CC       ?= gcc
CFLAGS   ?= -O3 -std=c11 -Wall -Wextra -Werror=implicit-function-declaration -fPIC
CPPFLAGS ?= -Isrc
LDFLAGS  ?=
LDLIBS   ?= -ltensorflowlite_c -lm

# Set TFLITE_PREFIX=/path/to/tflite if libtensorflowlite_c.so is outside system paths
ifdef TFLITE_PREFIX
TFLITE_ABS := $(abspath $(TFLITE_PREFIX))
CPPFLAGS += -I$(TFLITE_ABS)/include
LDFLAGS  += -L$(TFLITE_ABS)/lib -L$(TFLITE_ABS) \
            -Wl,-rpath,$(TFLITE_ABS)/lib -Wl,-rpath,$(TFLITE_ABS)
endif

SRCS := src/dsp.c src/vocab.c src/beam.c src/engine_tflite.c src/conch.c src/main.c
OBJS := $(SRCS:src/%.c=build/%.o)
BIN  := conch

.PHONY: all clean asan

all: $(BIN)

$(BIN): $(OBJS)
	$(CC) $(CFLAGS) $(OBJS) $(LDFLAGS) $(LDLIBS) -o $@

build/%.o: src/%.c
	@mkdir -p build
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

asan: CFLAGS = -O1 -g -std=c11 -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer
asan: LDFLAGS += -fsanitize=address,undefined
asan: clean $(BIN)

clean:
	rm -rf build $(BIN)
