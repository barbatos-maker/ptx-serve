#pragma once
#include <cupti_callbacks.h>
#include <string>

// cuobjdump on the executable alone misses cuBLASLt's runtime-loaded code.
// Subscribe only to module loads, which occur before the timed graph replays.
struct Modules {
    CUpti_SubscriberHandle sub{};
    static void CUPTIAPI save(void* directory, CUpti_CallbackDomain, CUpti_CallbackId, const void* data) {
        auto resource = static_cast<const CUpti_ResourceData*>(data);
        auto mod = static_cast<const CUpti_ModuleResourceData*>(resource->resourceDescriptor);
        if (!mod || !mod->pCubin || !mod->cubinSize) return;
        std::string file = std::string(static_cast<char*>(directory)) + "/" +
                           std::to_string(mod->moduleId) + ".cubin";
        FILE* out = fopen(file.c_str(), "wb");
        CHECK(out && fwrite(mod->pCubin, 1, mod->cubinSize, out) == mod->cubinSize &&
              !fclose(out), "cannot save module %s", file.c_str());
    }
    Modules() {
        if (auto path = getenv("BENCH_CUBINS")) {
            CHECK(cuptiSubscribe(&sub, save, path) == CUPTI_SUCCESS, "CUPTI subscription");
            CHECK(cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_RESOURCE,
                                      CUPTI_CBID_RESOURCE_MODULE_LOADED) == CUPTI_SUCCESS, "CUPTI callback");
        }
    }
    ~Modules() { if (sub) CHECK(cuptiUnsubscribe(sub) == CUPTI_SUCCESS, "CUPTI unsubscribe"); }
};
