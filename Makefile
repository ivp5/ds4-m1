# DeepSeek V4.1 Flash 1214 on a Mac with an M1 Max and 64 GB
#   make deepseek-setup   builds the programs, downloads the model and checks every file
#   make deepseek-plan    shows what is missing and changes nothing
#   make deepseek         builds the programs only
.PHONY: deepseek deepseek-setup deepseek-plan
deepseek:
	@python3 -B m1max/setup.py tools
	$(MAKE) -j8 -C m1max
deepseek-setup: deepseek
	@python3 -B m1max/setup.py
deepseek-plan:
	@python3 -B m1max/setup.py plan
