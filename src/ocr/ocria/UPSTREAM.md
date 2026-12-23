Native text recognition engine from Apache-2.0 licensed
[LiteParse](https://github.com/run-llama/liteparse), commit
1b17ff470e878ca619e708ec0e34a7384ab644fb (OCRia-nano model 1.5.2).
The copied engine retains the upstream line detector, router, CTC decoding,
geometry and session pools. Integration changes remove PDF parser/server/lazy
engine adapters and use std::time on native builds. Original license included.
