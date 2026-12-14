/*
 * CrossJIT Tier-B LLVM ORC Dynamic Loader.
 *
 * Loads libcrossjit_llvm.{dylib,so} lazily via dlopen/dlsym so Providers have
 * zero link-time dependency on libLLVM. Kept free of Python/NumPy headers.
 */
#ifndef CROSSJIT_RUNTIME_CJ_LOADER_H
#define CROSSJIT_RUNTIME_CJ_LOADER_H

#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__) || defined(__linux__)
#include <dlfcn.h>
#endif

#include "cj_llvm_orc.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int loaded;
    CjTierBCompileFn compile_1d;
    CjTierBCompile2DFn compile_2d;
    CjTierBCompileGraphFn compile_graph;
    CjTierBGetStatsFn get_stats;
} CjTierBLoader;

/*
 * Lazily load libcrossjit_llvm.{dylib,so}.
 * - disable_env: optional env var name; if set to "0", Tier-B is disabled.
 * - lib_path_env: optional env var name holding an explicit shared library path.
 * - anchor_sym: optional function/symbol address inside the caller's DSO so
 *               libcrossjit_llvm can be discovered alongside it via dladdr().
 * Returns 1 if Tier-B is available, 0 otherwise.
 */
static inline int
cj_tierb_loader_ensure(
    CjTierBLoader *loader,
    const char *disable_env,
    const char *lib_path_env,
    const void *anchor_sym)
{
    if (loader == NULL) {
        return 0;
    }
    if (loader->loaded) {
        return loader->compile_1d != NULL;
    }
    loader->loaded = 1;

    if (disable_env != NULL) {
        const char *env = getenv(disable_env);
        if (env != NULL && strcmp(env, "0") == 0) {
            return 0;
        }
    }

#if defined(__APPLE__) || defined(__linux__)
    void *handle = NULL;
    if (lib_path_env != NULL) {
        const char *lib_env = getenv(lib_path_env);
        if (lib_env != NULL && lib_env[0] != '\0') {
            handle = dlopen(lib_env, RTLD_NOW | RTLD_LOCAL);
        }
    }
    if (handle == NULL) {
        const void *probe = anchor_sym != NULL ? anchor_sym : (const void *)&cj_tierb_loader_ensure;
        Dl_info dl_info;
        if (dladdr(probe, &dl_info) && dl_info.dli_fname != NULL) {
            const char *slash = strrchr(dl_info.dli_fname, '/');
            if (slash != NULL) {
                size_t dir_len = (size_t)(slash - dl_info.dli_fname);
                char path[1024];
#if defined(__APPLE__)
                const char *libname = "/libcrossjit_llvm.dylib";
#else
                const char *libname = "/libcrossjit_llvm.so";
#endif
                if (dir_len + strlen(libname) + 1 < sizeof(path)) {
                    memcpy(path, dl_info.dli_fname, dir_len);
                    strcpy(path + dir_len, libname);
                    handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
                }
            }
        }
    }
    if (handle != NULL) {
        loader->compile_1d = (CjTierBCompileFn)dlsym(handle, "cj_tierb_get_or_compile");
        loader->compile_2d = (CjTierBCompile2DFn)dlsym(handle, "cj_tierb_get_or_compile_2d");
        loader->compile_graph = (CjTierBCompileGraphFn)dlsym(handle, "cj_tierb_compile_graph");
        loader->get_stats = (CjTierBGetStatsFn)dlsym(handle, "cj_tierb_get_stats");
    }
#else
    (void)lib_path_env;
    (void)anchor_sym;
#endif
    return loader->compile_1d != NULL;
}

#ifdef __cplusplus
}
#endif

#endif /* CROSSJIT_RUNTIME_CJ_LOADER_H */
