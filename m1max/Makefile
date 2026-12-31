# DeepSeek V4.1 Flash 1214 on an M1 Max with 64 GB: antirez's ds4-agent, ds4-server and ds4 on an engine for this model
CC ?= cc
CFLAGS := -O2 -mcpu=native -w -std=c99
LDLIBS := -lm -pthread -framework Foundation -framework Metal -framework Accelerate
FRONT := cache_plan.o ds4_help.o ds4_kvstore.o ds4_prompt_prefix.o linenoise.o ds4_image.o ds4_gpu_args.o ds4_ssd.o engine.o one_thread.o
NEEDS := $(wildcard *.h) Makefile

.PHONY: all clean
all: ds4-agent ds4-server ds4

ds4-agent: ds4_agent.o ds4_web.o $(FRONT) | trash/rm hands
ds4-server: ds4_server.o rax.o $(FRONT)
ds4: ds4_cli.o $(FRONT)
ds4-agent ds4-server ds4:
	$(CC) -Wl,-dead_strip -o $@ $^ $(LDLIBS)
hands: hands.c
	$(CC) -O2 -w -o $@ $<
trash/rm: trash_rm.c
	mkdir -p trash && $(CC) -O2 -w -o $@ $<

# ds4-agent can go on with a remote model (--api, /connect): libcurl comes with macOS
ds4_agent.o: CFLAGS += -DDS4_AGENT_CURL
ds4-agent: LDLIBS += -lcurl
# antirez's programs are written with threads; here these are tasks on one thread
ds4_agent.o ds4_web.o ds4_server.o ds4_cli.o linenoise.o: CFLAGS += -include one_thread.h
%.o: %.c $(NEEDS)
	$(CC) $(CFLAGS) -c -o $@ $<
engine.o: engine.m $(NEEDS)
	$(CC) -O3 -mcpu=native -w -ffast-math -fobjc-arc -c -o $@ $<
clean:
	rm -f *.o *.d ds4-agent ds4-server ds4 trash/rm hands test-cache-plan test-cache-cli test-cache-pressure ds4-cache-test ds4-server-cache-test test-cache-metal

TESTFLAGS ?= -O2 -std=c99 -D_DEFAULT_SOURCE -Wall -Wextra -Werror
.PHONY: test-cache bench-cache cache-native
test-cache: test-cache-plan test-cache-cli test-cache-pressure
	./test-cache-plan
	./test-cache-cli
	./test-cache-pressure
bench-cache: test-cache-plan
	./test-cache-plan --benchmark
test-cache-plan: test_cache.c cache_plan.c cache_plan.h Makefile
	$(CC) $(TESTFLAGS) test_cache.c cache_plan.c -o $@
test-cache-cli: test_cache_cli.c ds4_ssd.c ds4_ssd.h Makefile
	$(CC) $(TESTFLAGS) test_cache_cli.c ds4_ssd.c -o $@
test-cache-pressure: test_cache_pressure.c cache_pressure.h Makefile
	$(CC) $(TESTFLAGS) test_cache_pressure.c -lm -o $@

cache-native: ds4-cache-test ds4-server-cache-test
engine_test.o: engine.m $(NEEDS)
	$(CC) -O3 -mcpu=native -w -ffast-math -fobjc-arc -DDS4_CACHE_TEST -c -o $@ $<
TEST_FRONT := $(filter-out engine.o,$(FRONT)) engine_test.o
ds4_cli_test.o: ds4_cli.c $(NEEDS)
	$(CC) $(CFLAGS) -DDS4_CACHE_TEST -include one_thread.h -c -o $@ $<
ds4-cache-test: ds4_cli_test.o $(TEST_FRONT)
ds4-server-cache-test: ds4_server.o rax.o $(TEST_FRONT)
ds4-cache-test ds4-server-cache-test:
	$(CC) -Wl,-dead_strip -o $@ $^ $(LDLIBS)

.PHONY: test-cache-native
test-cache-native: test-cache-metal
	./test-cache-metal
test-cache-metal: test_cache_native.m engine.m $(NEEDS) $(filter-out engine.o,$(FRONT))
	$(CC) -O2 -mcpu=native -w -fobjc-arc -Wl,-dead_strip -o $@ test_cache_native.m $(filter-out engine.o,$(FRONT)) $(LDLIBS)
