CXX      := g++
CXXFLAGS := -O3 -std=c++17 -march=native -funroll-loops \
            -fno-math-errno -fno-trapping-math -flto -fopenmp
LDFLAGS  := -fopenmp
ifeq ($(shell uname -s),Darwin)
  CXX := clang++
  ifeq ($(shell uname -m),arm64)
    # 通用 Apple Silicon（M1 及更新）+ macOS 12.0 起，便于拷贝到其他 Mac 直接运行
    # NEON 内核 + 随包分发的 LLVM OpenMP 运行时（vendor/libomp，Apache-2.0 with LLVM exceptions）
    OPENMP_DIR := vendor/libomp
    CXXFLAGS := -O3 -std=c++17 -mcpu=apple-m1 -funroll-loops \
                -fno-math-errno -fno-trapping-math -flto \
                -Wno-unknown-pragmas -mmacosx-version-min=12.0 \
                -Xpreprocessor -fopenmp -I$(OPENMP_DIR)
    LDFLAGS := -L$(OPENMP_DIR) -lomp \
               -Wl,-rpath,@loader_path -Wl,-rpath,@loader_path/vendor/libomp
  else
    CXXFLAGS += -Wno-unknown-pragmas -mmacosx-version-min=12.0
    LDFLAGS :=
  endif
endif
TARGET   := bitlut_cli
SRC      := src/bitlut_engine.cpp

.PHONY: all app dmg web clean

all: $(TARGET)

$(TARGET): $(SRC) Makefile
	$(CXX) $(CXXFLAGS) $(SRC) $(LDFLAGS) -o $(TARGET)

# 打包自包含的 macOS 应用（BitLUT 对话.app）
app: $(TARGET)
	./scripts/build_app.sh

# 生成可拖拽安装的 DMG（需先构建 app）
dmg: app
	./scripts/build_dmg.sh

# 生成免安装的网页版目录（双击 .command 启动）
web: $(TARGET)
	./scripts/build_web.sh

clean:
	rm -f $(TARGET)
