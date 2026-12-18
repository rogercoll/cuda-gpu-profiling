//! The event of the otel_gpu_v1 contract (`otel_gpu_v1_usdt.h` in the
//! profiler): a fixed header the profiler's eBPF program reads, followed by a
//! protobuf `Payload` message only the profiler decodes.

use std::mem::offset_of;

use prost::Message;

pub const PAYLOAD_MAX: usize = 4096;

const RUNTIME_CUDA: u64 = 1;

// What happened. The profiler ignores kinds it does not know.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Launch = 1,
    Kernel = 2,
    Fill = 3,
    CopyHtoD = 4,
    CopyDtoH = 5,
    CopyDtoD = 6,
    CopyHtoH = 7,
}

// The contract's Payload message, with the fields this agent sends. Zero and
// empty fields are left out of the encoding.
#[derive(Clone, PartialEq, Message)]
pub struct Payload {
    // The UUID of the GPU that did the work (hw.id)
    #[prost(string, tag = "1")]
    pub gpu: String,
    // Bytes, not a string: kernel names need not be UTF-8, and a cut one may not be.
    #[prost(bytes = "vec", tag = "2")]
    pub name: Vec<u8>,
    #[prost(uint64, tag = "4")]
    pub duration_ns: u64,
    #[prost(uint64, tag = "5")]
    pub bytes: u64,
    // Always CUDA, set by Event::work.
    #[prost(uint64, tag = "6")]
    pub runtime: u64,
    // The name of the GPU that did the work (hw.name).
    // Not in the otel_gpu_v1 contract yet
    #[prost(string, tag = "8")]
    pub gpu_name: String,
    // Where a MIG slice is: its GPU (hw.parent) and GPU instance, as DCGM's UUID
    // and GPU_I_ID. Optional, so that GPU instance 0 is still sent.
    // Not in the otel_gpu_v1 contract yet
    #[prost(string, tag = "9")]
    pub gpu_parent: String,
    #[prost(uint32, optional, tag = "10")]
    pub gpu_instance: Option<u32>,
}

#[repr(C)]
pub struct Event {
    // The profiler tells calls apart by the low 32 bits.
    correlation_id: u64,
    // 0 means 1.
    sample_weight: u32,
    kind: u16,
    payload_size: u16,
    payload: [u8; PAYLOAD_MAX],
}

const _: () = assert!(offset_of!(Event, payload) == 16);

impl Event {
    /// The GPU finished work for the call with this correlation id.
    pub fn work(kind: Kind, correlation_id: u64, sample_weight: u32, mut payload: Payload) -> Self {
        payload.runtime = RUNTIME_CUDA;
        // Only the name can be long, so cut it until the payload fits.
        let excess = payload.encoded_len().saturating_sub(PAYLOAD_MAX);
        payload
            .name
            .truncate(payload.name.len().saturating_sub(excess));

        let mut event = Self::new(kind, correlation_id, sample_weight);
        let mut buf = &mut event.payload[..];
        // Fits once cut; a panic would abort the application.
        if payload.encode(&mut buf).is_ok() {
            event.payload_size = (PAYLOAD_MAX - buf.len()) as u16;
        }
        event
    }

    /// An event without payload, e.g. a launch.
    pub fn new(kind: Kind, correlation_id: u64, sample_weight: u32) -> Self {
        Self {
            correlation_id,
            sample_weight,
            kind: kind as u16,
            payload_size: 0,
            payload: [0; PAYLOAD_MAX],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Event {
        fn payload(&self) -> &[u8] {
            &self.payload[..self.payload_size as usize]
        }
    }

    #[test]
    fn launch_header() {
        assert_eq!(std::mem::size_of::<Event>(), 16 + PAYLOAD_MAX);
        let event = Event::new(Kind::Launch, 1 << 32 | 42, 3);
        let header: [u8; 16] = unsafe { std::mem::transmute_copy(&event) };
        assert_eq!(header, [42, 0, 0, 0, 1, 0, 0, 0, 3, 0, 0, 0, 1, 0, 0, 0]);
        assert!(event.payload().is_empty());
    }

    #[test]
    fn kernel_payload() {
        let event = Event::work(
            Kind::Kernel,
            42,
            1,
            Payload {
                gpu: "GPU-x".into(),
                name: b"k1".to_vec(),
                duration_ns: 1500,
                gpu_name: "T4".into(),
                ..Default::default()
            },
        );
        assert_eq!(
            event.payload(),
            [
                0x0a, 0x05, b'G', b'P', b'U', b'-', b'x', 0x12, 0x02, b'k', b'1', 0x20, 0xdc, 0x0b,
                0x30, 0x01, 0x42, 0x02, b'T', b'4'
            ]
        );
    }

    // The first half of a GPU split in two, and a full-size slice at GPU instance 0
    #[test]
    fn mig_payload() {
        for gpu_instance in [0, 1] {
            let event = Event::work(
                Kind::Kernel,
                42,
                1,
                Payload {
                    gpu: "MIG-x".into(),
                    gpu_parent: "GPU-5a0c4e7b-93d2-4f6a-8b1e-2c7d9f3a6e10".into(),
                    gpu_instance: Some(gpu_instance),
                    ..Default::default()
                },
            );
            let payload = Payload::decode(event.payload()).unwrap();
            assert_eq!(
                payload.gpu_parent,
                "GPU-5a0c4e7b-93d2-4f6a-8b1e-2c7d9f3a6e10"
            );
            assert_eq!(payload.gpu_instance, Some(gpu_instance));
            // Field 10, varint: sent even when 0
            assert!(event.payload().ends_with(&[0x50, gpu_instance as u8]));
        }
    }

    #[test]
    fn copy_payload() {
        let event = Event::work(
            Kind::CopyHtoD,
            42,
            1,
            Payload {
                duration_ns: 10,
                bytes: 1000,
                ..Default::default()
            },
        );
        assert_eq!(event.kind, 4);
        assert_eq!(event.payload(), [0x20, 0x0a, 0x28, 0xe8, 0x07, 0x30, 0x01]);
    }

    #[test]
    fn long_name_is_cut() {
        let event = Event::work(
            Kind::Kernel,
            42,
            1,
            Payload {
                name: vec![b'a'; 5000],
                duration_ns: 1500,
                ..Default::default()
            },
        );
        assert_eq!(event.payload().len(), PAYLOAD_MAX);
        let payload = Payload::decode(event.payload()).unwrap();
        assert_eq!(payload.duration_ns, 1500);
        assert_eq!(payload.name, vec![b'a'; 4088]);
    }
}
