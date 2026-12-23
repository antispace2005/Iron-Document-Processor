//! Optional OpenCL acceleration for rectangular grayscale morphology.
//! CPU is retained unless the GPU returns identical pixels and wins a timed probe.
use anyhow::{Context, Result, ensure};
use opencl3::{
    command_queue::CommandQueue,
    context::Context as ClContext,
    device::{CL_DEVICE_TYPE_GPU, Device, get_all_devices},
    kernel::{ExecuteKernel, Kernel},
    memory::{Buffer, CL_MEM_READ_WRITE},
    program::Program,
    types::CL_BLOCKING,
};
use std::{ptr, time::Instant};

const SOURCE: &str = r#"
kernel void extreme(global const uchar* src, global uchar* dst,
                    uint w, uint h, uint radius, uint vertical, uint maximum) {
    uint i = get_global_id(0);
    if (i >= w*h) return;
    uint x=i%w, y=i/w;
    int pos=vertical ? (int)y : (int)x;
    int bound=vertical ? (int)h : (int)w;
    int lo=max(0,pos-(int)radius), hi=min(bound-1,pos+(int)radius);
    uchar value=maximum ? 0 : 255;
    for(int j=lo;j<=hi;j++){
        uint index=vertical ? (uint)j*w+x : y*w+(uint)j;
        value=maximum ? max(value,src[index]) : min(value,src[index]);
    }
    dst[i]=value;
}
"#;

struct OpenClMorphology {
    context: ClContext,
    queue: CommandQueue,
    kernel: Kernel,
}
impl OpenClMorphology {
    fn new() -> Result<Self> {
        let devices = get_all_devices(CL_DEVICE_TYPE_GPU).map_err(|e| anyhow::anyhow!("{e}"))?;
        let device = Device::new(*devices.first().context("No OpenCL GPU device")?);
        let context = ClContext::from_device(&device)?;
        let queue = CommandQueue::create_default(&context, 0)?;
        let program = Program::create_and_build_from_source(&context, SOURCE, "")
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let kernel = Kernel::create(&program, "extreme")?;
        Ok(Self {
            context,
            queue,
            kernel,
        })
    }
    fn close(&self, gray: &[u8], w: usize, h: usize, k: usize) -> Result<Vec<u8>> {
        ensure!(gray.len() == w * h, "Invalid morphology buffer");
        // SAFETY: buffers are sized to the validated pixel count. Blocking
        // transfers and the in-order command queue keep buffers alive.
        unsafe {
            let mut a = Buffer::<u8>::create(
                &self.context,
                CL_MEM_READ_WRITE,
                gray.len(),
                ptr::null_mut(),
            )?;
            let b = Buffer::<u8>::create(
                &self.context,
                CL_MEM_READ_WRITE,
                gray.len(),
                ptr::null_mut(),
            )?;
            self.queue
                .enqueue_write_buffer(&mut a, CL_BLOCKING, 0, gray, &[])?;
            let (w, h, r) = (w as u32, h as u32, (k / 2) as u32);
            for (src, dst, vertical, maximum) in [
                (&a, &b, 0u32, 1u32),
                (&b, &a, 1, 1),
                (&a, &b, 1, 0),
                (&b, &a, 0, 0),
            ] {
                ExecuteKernel::new(&self.kernel)
                    .set_arg(src)
                    .set_arg(dst)
                    .set_arg(&w)
                    .set_arg(&h)
                    .set_arg(&r)
                    .set_arg(&vertical)
                    .set_arg(&maximum)
                    .set_global_work_size(gray.len())
                    .enqueue_nd_range(&self.queue)?;
            }
            let mut output = vec![0; gray.len()];
            self.queue
                .enqueue_read_buffer(&a, CL_BLOCKING, 0, &mut output, &[])?;
            Ok(output)
        }
    }
}

pub struct MorphologyBackend {
    gpu: Option<OpenClMorphology>,
    pending: bool,
    selected_gpu: bool,
    reason: String,
}
impl MorphologyBackend {
    pub fn cpu() -> Self {
        Self {
            gpu: None,
            pending: false,
            selected_gpu: false,
            reason: "CPU requested".into(),
        }
    }
    pub fn auto() -> Self {
        match OpenClMorphology::new() {
            Ok(gpu) => Self {
                gpu: Some(gpu),
                pending: true,
                selected_gpu: false,
                reason: "OpenCL GPU awaiting benchmark".into(),
            },
            Err(err) => Self {
                gpu: None,
                pending: false,
                selected_gpu: false,
                reason: format!("No usable OpenCL GPU: {err}"),
            },
        }
    }
    pub fn name(&self) -> &str {
        if self.selected_gpu {
            "GPU (OpenCL morphology)"
        } else {
            "CPU (Rust/Rayon morphology)"
        }
    }
    pub fn reason(&self) -> &str {
        &self.reason
    }
    pub(crate) fn close(
        &mut self,
        gray: &[u8],
        w: usize,
        h: usize,
        k: usize,
        cpu: impl Fn() -> Vec<u8>,
    ) -> Vec<u8> {
        if gray.len() < 262_144 {
            return cpu();
        }
        if self.pending {
            self.pending = false;
            let start = Instant::now();
            let cpu_result = cpu();
            let cpu_time = start.elapsed();
            if let Some(gpu) = &self.gpu {
                let _ = gpu.close(gray, w, h, k);
                let start = Instant::now();
                match gpu.close(gray, w, h, k) {
                    Ok(result)
                        if result == cpu_result
                            && start.elapsed().as_secs_f64() < cpu_time.as_secs_f64() * 0.9 =>
                    {
                        self.selected_gpu = true;
                        self.reason = "OpenCL morphology matched CPU pixels and was faster".into();
                        return result;
                    }
                    Ok(result) if result != cpu_result => {
                        self.reason = "OpenCL output differed from CPU; CPU retained".into()
                    }
                    Ok(_) => self.reason = "CPU morphology was faster in the benchmark".into(),
                    Err(err) => self.reason = format!("OpenCL morphology failed: {err}"),
                }
            }
            self.gpu = None;
            return cpu_result;
        }
        if self.selected_gpu {
            if let Some(gpu) = &self.gpu {
                match gpu.close(gray, w, h, k) {
                    Ok(result) => return result,
                    Err(err) => self.reason = format!("OpenCL fallback: {err}"),
                }
            }
            self.selected_gpu = false;
            self.gpu = None;
        }
        cpu()
    }
}
