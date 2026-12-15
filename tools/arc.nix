{ pkgs ? import <nixpkgs> {} }:
pkgs.buildFHSEnv {
  name = "serina-arc";
  extraBuildCommands = ''
    ln -s "$(basename "$(find "$out/usr/bin" -name "ocloc-*" -print -quit)")" "$out/usr/bin/ocloc"
  '';
  targetPkgs = p: with p; [
    gcc.cc gcc.cc.lib glibc.dev linuxHeaders binutils-unwrapped
    cmake ninja gitMinimal pkg-config zlib libxml2 libedit ncurses
    libffi libdrm libva ocl-icd clinfo level-zero intel-compute-runtime
    intel-compute-runtime.drivers intel-graphics-compiler intel-gmmlib
    tbb python3 jsoncpp libuuid
  ];
  extraOutputsToInstall = [ "dev" ];
  extraBwrapArgs = [
    ''--ro-bind "$SERINA_ROOT/.local/opt" /opt''
    ''--bind "$SERINA_ROOT/.local" /serina''
    ''--ro-bind "$SERINA_ROOT" /serina-src''
  ];
  profile = ''
    export ONEAPI_ROOT=/opt/intel/oneapi
    export CMPLR_ROOT="$ONEAPI_ROOT/compiler/2026.2"
    export TBBROOT="$ONEAPI_ROOT/tbb/2023.2"
    export PATH="$CMPLR_ROOT/bin:$PATH"
    export LD_LIBRARY_PATH="$CMPLR_ROOT/lib:$CMPLR_ROOT/opt/compiler/lib:$TBBROOT/lib:$ONEAPI_ROOT/umf/1.2/lib:$ONEAPI_ROOT/tcm/1.6/lib:/usr/lib:/usr/lib64"
    export CMAKE_PREFIX_PATH="$TBBROOT"
    export OCL_ICD_VENDORS=${pkgs.intel-compute-runtime}/etc/OpenCL/vendors
  '';
  runScript = "bash";
}
