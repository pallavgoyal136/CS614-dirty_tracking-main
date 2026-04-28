cmd_/home/cs614/data/NVIDIA-Linux-x86_64-575.51.03/kernel/nvidia-uvm/nvstatus.o := cc -Wp,-MMD,/home/cs614/data/NVIDIA-Linux-x86_64-575.51.03/kernel/nvidia-uvm/.nvstatus.o.d  -nostdinc -I./arch/x86/include -I./arch/x86/include/generated  -I./include -I./arch/x86/include/uapi -I./arch/x86/include/generated/uapi -I./include/uapi -I./include/generated/uapi -include ./include/linux/compiler-version.h -include ./include/linux/kconfig.h -include ./include/linux/compiler_types.h -D__KERNEL__ -fmacro-prefix-map=./= -Wall -Wundef -Werror=strict-prototypes -Wno-trigraphs -fno-strict-aliasing -fno-common -fshort-wchar -fno-PIE -Werror=implicit-function-declaration -Werror=implicit-int -Werror=return-type -Wno-format-security -std=gnu11 -mno-sse -mno-mmx -mno-sse2 -mno-3dnow -mno-avx -fcf-protection=none -m64 -falign-jumps=1 -falign-loops=1 -mno-80387 -mno-fp-ret-in-387 -mpreferred-stack-boundary=3 -mskip-rax-setup -mtune=generic -mno-red-zone -mcmodel=kernel -Wno-sign-compare -fno-asynchronous-unwind-tables -mindirect-branch=thunk-extern -mindirect-branch-register -mfunction-return=thunk-extern -fno-jump-tables -fno-delete-null-pointer-checks -Wno-frame-address -Wno-format-truncation -Wno-format-overflow -Wno-address-of-packed-member -O2 --param=allow-store-data-races=0 -Wframe-larger-than=2048 -fstack-protector-strong -Wno-main -Wno-unused-but-set-variable -Wno-unused-const-variable -fomit-frame-pointer -fno-stack-clash-protection -Wdeclaration-after-statement -Wvla -Wno-pointer-sign -Wcast-function-type -Wno-stringop-truncation -Wno-stringop-overflow -Wno-restrict -Wno-maybe-uninitialized -Werror -Wno-alloc-size-larger-than -Wimplicit-fallthrough=5 -fno-strict-overflow -fno-stack-check -fconserve-stack -Werror=date-time -Werror=incompatible-pointer-types -Werror=designated-init -Wno-packed-not-aligned -Wno-error=implicit-function-declaration -Wno-error -I/home/cs614/data/NVIDIA-Linux-x86_64-575.51.03/kernel/common/inc -I/home/cs614/data/NVIDIA-Linux-x86_64-575.51.03/kernel -Wall -Wno-cast-qual -Wno-format-extra-args -D__KERNEL__ -DMODULE -DNVRM -DNV_VERSION_STRING=\"575.51.03\" -DNV_FILESYSTEM_ACCESS_AVAILABLE=1 -Wno-unused-function -Wuninitialized -fno-strict-aliasing -ffreestanding -mno-red-zone -mcmodel=kernel -DNV_UVM_ENABLE -Werror=undef -DNV_SPECTRE_V2=0 -DNV_KERNEL_INTERFACE_LAYER -DNVIDIA_UVM_ENABLED -DNVIDIA_UNDEF_LEGACY_BIT_MACROS -DLinux -D__linux__ -I/home/cs614/data/NVIDIA-Linux-x86_64-575.51.03/kernel/nvidia-uvm  -DMODULE  -DKBUILD_BASENAME='"nvstatus"' -DKBUILD_MODNAME='"nvidia_uvm"' -D__KBUILD_MODNAME=kmod_nvidia_uvm -c -o /home/cs614/data/NVIDIA-Linux-x86_64-575.51.03/kernel/nvidia-uvm/nvstatus.o /home/cs614/data/NVIDIA-Linux-x86_64-575.51.03/kernel/nvidia-uvm/nvstatus.c   ; ./tools/objtool/objtool --hacks=jump_label --hacks=noinstr --orc --retpoline --rethunk --static-call --uaccess   --module /home/cs614/data/NVIDIA-Linux-x86_64-575.51.03/kernel/nvidia-uvm/nvstatus.o

source_/home/cs614/data/NVIDIA-Linux-x86_64-575.51.03/kernel/nvidia-uvm/nvstatus.o := /home/cs614/data/NVIDIA-Linux-x86_64-575.51.03/kernel/nvidia-uvm/nvstatus.c

deps_/home/cs614/data/NVIDIA-Linux-x86_64-575.51.03/kernel/nvidia-uvm/nvstatus.o := \
  include/linux/compiler-version.h \
    $(wildcard include/config/CC_VERSION_TEXT) \
  include/linux/kconfig.h \
    $(wildcard include/config/CPU_BIG_ENDIAN) \
    $(wildcard include/config/BOOGER) \
    $(wildcard include/config/FOO) \
  include/linux/compiler_types.h \
    $(wildcard include/config/DEBUG_INFO_BTF) \
    $(wildcard include/config/PAHOLE_HAS_BTF_TAG) \
    $(wildcard include/config/HAVE_ARCH_COMPILER_H) \
    $(wildcard include/config/CC_HAS_ASM_INLINE) \
  include/linux/compiler_attributes.h \
  include/linux/compiler-gcc.h \
    $(wildcard include/config/RETPOLINE) \
    $(wildcard include/config/ARCH_USE_BUILTIN_BSWAP) \
    $(wildcard include/config/SHADOW_CALL_STACK) \
    $(wildcard include/config/KCOV) \
  /home/cs614/data/NVIDIA-Linux-x86_64-575.51.03/kernel/common/inc/nvstatus.h \
  /home/cs614/data/NVIDIA-Linux-x86_64-575.51.03/kernel/common/inc/nvtypes.h \
  /home/cs614/data/NVIDIA-Linux-x86_64-575.51.03/kernel/common/inc/cpuopsys.h \
  /home/cs614/data/NVIDIA-Linux-x86_64-575.51.03/kernel/common/inc/nvstatuscodes.h \
  /home/cs614/data/NVIDIA-Linux-x86_64-575.51.03/kernel/common/inc/nvstatuscodes.h \

/home/cs614/data/NVIDIA-Linux-x86_64-575.51.03/kernel/nvidia-uvm/nvstatus.o: $(deps_/home/cs614/data/NVIDIA-Linux-x86_64-575.51.03/kernel/nvidia-uvm/nvstatus.o)

$(deps_/home/cs614/data/NVIDIA-Linux-x86_64-575.51.03/kernel/nvidia-uvm/nvstatus.o):

/home/cs614/data/NVIDIA-Linux-x86_64-575.51.03/kernel/nvidia-uvm/nvstatus.o: $(wildcard ./tools/objtool/objtool)
