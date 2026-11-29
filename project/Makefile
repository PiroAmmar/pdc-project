MPICC   ?= mpicc
CC      ?= gcc
CFLAGS  ?= -O3 -march=native -Wall -Wextra -std=c11 -D_POSIX_C_SOURCE=200809L
OMPFLAG ?= -fopenmp
LDLIBS  = -lm

SRC  = src
BIN  = bin
HDRS = $(SRC)/mc_common.h $(SRC)/mc_cli.h

P    ?= 2
T    ?= 2
N    ?= 1e8
MODE ?= both

all: $(BIN)/seq_mc $(BIN)/hybrid_mc

$(BIN):
	mkdir -p $(BIN)

$(BIN)/seq_mc: $(SRC)/seq_mc.c $(HDRS) | $(BIN)
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

$(BIN)/hybrid_mc: $(SRC)/hybrid_mc.c $(HDRS) | $(BIN)
	$(MPICC) $(CFLAGS) $(OMPFLAG) -o $@ $< $(LDLIBS)

seq: all
	./$(BIN)/seq_mc -m $(MODE) -n $(N)

run: all
	bash -c 'source scripts/mpi_env.sh && run_hybrid $(P) $(T) -m $(MODE) -n $(N)'

demo: all
	python3 web/server.py

test: all
	bash scripts/test.sh

bench: all
	bash scripts/benchmark.sh

plots:
	python3 scripts/plot_results.py results/results.csv results/plots

clean:
	rm -rf $(BIN)

.PHONY: all seq run demo test bench plots clean
