#include "common-context.cuh"

void ggml_cuda_attn_kvbits(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_attn_kvbits_supported(int device, const ggml_tensor * dst);
