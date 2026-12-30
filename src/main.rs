use std::env;
use std::fs::File;
use std::io::{self, Read};

fn main() -> io::Result<()> {
    let path = env::args().nth(1).expect("usage: gguf-peek <file.gguf>");
    let mut f = File::open(&path)?;

    let mut head = [0u8; 8];
    f.read_exact(&mut head)?;
    if &head[0..4] != b"GGUF" {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a gguf"));
    }
    let version = u32::from_le_bytes(head[4..8].try_into().unwrap());

    let mut counts = [0u8; 16];
    f.read_exact(&mut counts)?;
    let tensors = u64::from_le_bytes(counts[0..8].try_into().unwrap());
    let meta = u64::from_le_bytes(counts[8..16].try_into().unwrap());

    println!("version   {version}");
    println!("tensors   {tensors}");
    println!("metadata  {meta}");
    Ok(())
}