# DeepSeek V4.1 Flash 1214 on an M1 Max with 64 GB: antirez's ds4-agent, ds4-server and ds4 on an engine for this model
CC ?= cc
CFLAGS := -O2 -mcpu=native -w -std=c99
LDLIBS := -lm -pthread -framework Foundation -framework Metal -framework Accelerate
FRONT := ds4_help.o ds4_kvstore.o ds4_prompt_prefix.o linenoise.o ds4_image.o ds4_gpu_args.o ds4_ssd.o engine.o one_thread.o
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
engine.o: engine.m $(wildcard lessthink/*.inc) $(NEEDS)
	$(CC) -O3 -mcpu=native -w -ffast-math -fobjc-arc -c -o $@ $<
test-math test-engine: test-%: lessthink/test_%.m engine.m $(wildcard lessthink/*.inc) $(NEEDS) $(filter-out engine.o,$(FRONT))
	$(CC) -O3 -mcpu=native -w -ffast-math -fobjc-arc -Wl,-dead_strip -o $@ $< $(filter-out engine.o,$(FRONT)) $(LDLIBS)
clean:
	rm -f *.o *.d ds4-agent ds4-server ds4 trash/rm hands test-math test-engine
