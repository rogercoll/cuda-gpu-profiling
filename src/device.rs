//! The GPUs the app uses, named by UUID as NVML, DCGM and Beyla do, so that
//! profiles can be joined with GPU metrics (`hw.id`).

use std::collections::hash_map::{Entry, HashMap};
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr;
use std::sync::{Mutex, OnceLock};

use crate::dl;
use crate::error::{Error, Result};

// cuda.h
type CUresult = c_int;
type CUdevice = c_int;
const CUDA_SUCCESS: CUresult = 0;
type CuDeviceGet = unsafe extern "C" fn(device: *mut CUdevice, ordinal: c_int) -> CUresult;
type CuDeviceGetUuid = unsafe extern "C" fn(uuid: *mut [u8; 16], device: CUdevice) -> CUresult;
type CuDeviceGetName =
    unsafe extern "C" fn(name: *mut c_char, len: c_int, device: CUdevice) -> CUresult;

// nvml.h
type NvmlReturn = c_int;
type NvmlDevice = *mut c_void;
const NVML_SUCCESS: NvmlReturn = 0;
const NVML_ERROR_NOT_FOUND: NvmlReturn = 6;
const NVML_DEVICE_UUID_V2_BUFFER_SIZE: usize = 96;
type NvmlInit = unsafe extern "C" fn() -> NvmlReturn;
type NvmlDeviceGetHandleByUuid =
    unsafe extern "C" fn(uuid: *const c_char, device: *mut NvmlDevice) -> NvmlReturn;
type NvmlDeviceGetDeviceHandleFromMigDeviceHandle =
    unsafe extern "C" fn(mig: NvmlDevice, device: *mut NvmlDevice) -> NvmlReturn;
type NvmlDeviceGetUuid =
    unsafe extern "C" fn(device: NvmlDevice, uuid: *mut c_char, len: c_uint) -> NvmlReturn;
type NvmlDeviceGetGpuInstanceId =
    unsafe extern "C" fn(device: NvmlDevice, id: *mut c_uint) -> NvmlReturn;

/// Prefix of a whole GPU's UUID, as NVML and nvidia-smi -L print it
const GPU_UUID_PREFIX: &str = "GPU-";
/// Prefix of a MIG slice's UUID, as NVML and nvidia-smi -L print it (driver R470+)
const MIG_UUID_PREFIX: &str = "MIG-";

/// A GPU, as hw.id and hw.name name it
#[derive(Clone)]
pub struct Device {
    pub uuid: String,
    pub name: String,
    // Only for a MIG slice
    pub(crate) mig: Option<Mig>,
}

/// Where a MIG slice is, as DCGM labels it: the GPU's UUID and the GPU_I_ID
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Mig {
    pub(crate) parent: String,
    pub(crate) gpu_instance: u32,
}

impl Device {
    // As nvidia-smi -L prints it: CUDA gives a MIG slice its own UUID, which only
    // `mig` can tell apart from a whole GPU's.
    fn new(uuid: [u8; 16], name: String, mig: impl FnOnce(&str) -> Option<Mig>) -> Self {
        let hex: String = uuid.iter().map(|b| format!("{b:02x}")).collect();
        let uuid = format!(
            "{}-{}-{}-{}-{}",
            &hex[..8],
            &hex[8..12],
            &hex[12..16],
            &hex[16..20],
            &hex[20..]
        );
        let mig = mig(&format!("{MIG_UUID_PREFIX}{uuid}"));
        let prefix = if mig.is_some() {
            MIG_UUID_PREFIX
        } else {
            GPU_UUID_PREFIX
        };
        Self {
            uuid: format!("{prefix}{uuid}"),
            name,
            mig,
        }
    }
}

// CUDA only knows the slice; NVML knows the GPU and the instance it is.
struct Nvml {
    get_handle_by_uuid: NvmlDeviceGetHandleByUuid,
    get_parent: NvmlDeviceGetDeviceHandleFromMigDeviceHandle,
    get_uuid: NvmlDeviceGetUuid,
    get_gpu_instance_id: NvmlDeviceGetGpuInstanceId,
}

impl Nvml {
    fn load() -> Result<Self> {
        // Mounted by the NVIDIA container runtime, next to libcuda
        let handle = dl::open(&[c"libnvidia-ml.so.1"])?;
        unsafe {
            let init: NvmlInit = dl::symbol(handle, c"nvmlInit_v2")?;
            Self::check("nvmlInit_v2", init())?;
            Ok(Self {
                get_handle_by_uuid: dl::symbol(handle, c"nvmlDeviceGetHandleByUUID")?,
                get_parent: dl::symbol(handle, c"nvmlDeviceGetDeviceHandleFromMigDeviceHandle")?,
                get_uuid: dl::symbol(handle, c"nvmlDeviceGetUUID")?,
                get_gpu_instance_id: dl::symbol(handle, c"nvmlDeviceGetGpuInstanceId")?,
            })
        }
    }

    // None for a whole GPU, an error when NVML can't tell
    fn lookup_mig(&self, slice: &str) -> Result<Option<Mig>> {
        let Ok(slice) = CString::new(slice) else {
            return Ok(None);
        };
        let mut device = ptr::null_mut();
        let mut parent = ptr::null_mut();
        let mut uuid = [0u8; NVML_DEVICE_UUID_V2_BUFFER_SIZE];
        let mut gpu_instance = 0;
        unsafe {
            match (self.get_handle_by_uuid)(slice.as_ptr(), &mut device) {
                // No slice has the UUID of a whole GPU
                NVML_ERROR_NOT_FOUND => return Ok(None),
                code => Self::check("nvmlDeviceGetHandleByUUID", code)?,
            }
            Self::check(
                "nvmlDeviceGetDeviceHandleFromMigDeviceHandle",
                (self.get_parent)(device, &mut parent),
            )?;
            Self::check(
                "nvmlDeviceGetUUID",
                (self.get_uuid)(parent, uuid.as_mut_ptr().cast(), uuid.len() as c_uint),
            )?;
            Self::check(
                "nvmlDeviceGetGpuInstanceId",
                (self.get_gpu_instance_id)(device, &mut gpu_instance),
            )?;
        }
        // Read within the buffer even if NVML left no NUL: this runs inside the app
        let len = uuid.iter().position(|&b| b == 0).unwrap_or(uuid.len());
        Ok(Some(Mig {
            parent: String::from_utf8_lossy(&uuid[..len]).into_owned(),
            gpu_instance,
        }))
    }

    fn check(function: &'static str, code: NvmlReturn) -> Result<()> {
        match code {
            NVML_SUCCESS => Ok(()),
            code => Err(Error::Nvml { function, code }),
        }
    }
}

pub struct Devices {
    get: CuDeviceGet,
    get_uuid: CuDeviceGetUuid,
    get_name: CuDeviceGetName,
    // Loaded on the first lookup, on CUPTI's or the exporter's thread: nvmlInit can be
    // slow and must not run inside the app's cuInit. Without it, MIG slices are named as GPUs.
    nvml: OnceLock<Option<Nvml>>,
    // By CUDA ordinal. Records arrive on CUPTI's threads.
    known: Mutex<HashMap<u32, Device>>,
}

impl Devices {
    pub fn load() -> Result<Self> {
        // Loaded already: the driver is what loads the agent
        let handle = dl::open(&[c"libcuda.so.1"])?;
        unsafe {
            Ok(Self {
                get: dl::symbol(handle, c"cuDeviceGet")?,
                get_uuid: dl::symbol(handle, c"cuDeviceGetUuid_v2")?,
                get_name: dl::symbol(handle, c"cuDeviceGetName")?,
                nvml: OnceLock::new(),
                known: Mutex::new(HashMap::new()),
            })
        }
    }

    /// The GPU with this CUDA ordinal, queried once
    pub fn get(&self, ordinal: u32) -> Option<Device> {
        let mut known = self.known.lock().ok()?;
        let device = match known.entry(ordinal) {
            Entry::Occupied(known) => known.into_mut(),
            Entry::Vacant(unknown) => {
                let device = self.query(ordinal)?;
                match &device.mig {
                    Some(mig) => log::info!(
                        "device {ordinal}: {} {}, GPU instance {} of {}",
                        device.name,
                        device.uuid,
                        mig.gpu_instance,
                        mig.parent
                    ),
                    None => log::info!("device {ordinal}: {} {}", device.name, device.uuid),
                }
                unknown.insert(device)
            }
        };
        Some(device.clone())
    }

    fn query(&self, ordinal: u32) -> Option<Device> {
        let mut device = 0;
        let mut uuid = [0u8; 16];
        let mut name = [0 as c_char; 256];
        unsafe {
            if (self.get)(&mut device, ordinal as c_int) != CUDA_SUCCESS
                || (self.get_uuid)(&mut uuid, device) != CUDA_SUCCESS
                || (self.get_name)(name.as_mut_ptr(), name.len() as c_int, device) != CUDA_SUCCESS
            {
                return None;
            }
            let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            // A failed lookup names the slice as a whole GPU too, but says so
            Some(Device::new(uuid, name, |slice| {
                self.nvml
                    .get_or_init(|| {
                        Nvml::load()
                            .inspect_err(|e| log::warn!("nvml: {e}, MIG slices are named as GPUs"))
                            .ok()
                    })
                    .as_ref()?
                    .lookup_mig(slice)
                    .inspect_err(|e| log::warn!("nvml: {e}, {slice} is named as a GPU"))
                    .ok()?
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const UUID: [u8; 16] = [
        0xef, 0x7d, 0x1b, 0x2a, 0x0a, 0x4b, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99,
        0x00,
    ];

    #[test]
    fn gpu_like_nvml() {
        let device = Device::new(UUID, "NVIDIA L4".into(), |_| None);
        assert_eq!(device.uuid, "GPU-ef7d1b2a-0a4b-1122-3344-556677889900");
        assert_eq!(device.mig, None);
    }

    // A GPU split into two 3g.40gb halves, as DCGM labels them
    // (UUID, GPU_I_ID). The UUIDs are made up.
    #[test]
    fn mig_slice_like_dcgm() {
        let parent = "GPU-5a0c4e7b-93d2-4f6a-8b1e-2c7d9f3a6e10";
        for gpu_instance in [1, 2] {
            let device = Device::new(UUID, "NVIDIA A100-SXM4-80GB".into(), |slice| {
                assert_eq!(slice, "MIG-ef7d1b2a-0a4b-1122-3344-556677889900");
                Some(Mig {
                    parent: parent.into(),
                    gpu_instance,
                })
            });
            assert_eq!(device.uuid, "MIG-ef7d1b2a-0a4b-1122-3344-556677889900");
            assert_eq!(
                device.mig,
                Some(Mig {
                    parent: parent.into(),
                    gpu_instance
                })
            );
        }
    }
}
