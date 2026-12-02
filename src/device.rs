//! The GPUs the app uses, named by UUID as NVML, DCGM and Beyla do, so that
//! profiles can be joined with GPU metrics (`hw.id`).

use std::collections::hash_map::{Entry, HashMap};
use std::ffi::{c_char, c_int, CStr};
use std::sync::Mutex;

use crate::dl;
use crate::error::Result;

// cuda.h
type CUresult = c_int;
type CUdevice = c_int;
const CUDA_SUCCESS: CUresult = 0;
type CuDeviceGet = unsafe extern "C" fn(device: *mut CUdevice, ordinal: c_int) -> CUresult;
type CuDeviceGetUuid = unsafe extern "C" fn(uuid: *mut [u8; 16], device: CUdevice) -> CUresult;
type CuDeviceGetName =
    unsafe extern "C" fn(name: *mut c_char, len: c_int, device: CUdevice) -> CUresult;

/// A GPU, as hw.id and hw.name name it
#[derive(Clone)]
pub struct Device {
    pub uuid: String,
    pub name: String,
}

impl Device {
    // As nvidia-smi -L and NVML print it
    fn format_uuid(b: [u8; 16]) -> String {
        format!(
            "GPU-{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
            b[14], b[15]
        )
    }
}

pub struct Devices {
    get: CuDeviceGet,
    get_uuid: CuDeviceGetUuid,
    get_name: CuDeviceGetName,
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
                log::info!("device {ordinal}: {} {}", device.name, device.uuid);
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
            Some(Device {
                uuid: Device::format_uuid(uuid),
                name: CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned(),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uuid_like_nvml() {
        let b = [
            0xef, 0x7d, 0x1b, 0x2a, 0x0a, 0x4b, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
            0x99, 0x00,
        ];
        assert_eq!(
            Device::format_uuid(b),
            "GPU-ef7d1b2a-0a4b-1122-3344-556677889900"
        );
    }
}
