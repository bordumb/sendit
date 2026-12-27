//! Encrypting sealed test data in 1 MiB pieces.

use chacha20poly1305::aead::stream::{DecryptorBE32, EncryptorBE32};
use chacha20poly1305::{KeyInit, XChaCha20Poly1305};
use rand_core::{OsRng, RngCore};
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

const MAGIC: &[u8; 8] = b"SDSEAL1\n";
const PIECE: usize = 1 << 20;
const TAG: usize = 16;

fn broken(text: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, text.to_owned())
}

fn cipher(key: &str) -> io::Result<XChaCha20Poly1305> {
    let mut bytes = [0u8; 32];
    if key.len() != 64 {
        return Err(broken("the key must be 64 hex characters"));
    }
    for (i, byte) in bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&key[2 * i..2 * i + 2], 16).map_err(|_| broken("bad key"))?;
    }
    Ok(XChaCha20Poly1305::new(&bytes.into()))
}

fn read_full(input: &mut impl Read, buffer: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0;
    while filled < buffer.len() {
        match input.read(&mut buffer[filled..])? {
            0 => break,
            read => filled += read,
        }
    }
    Ok(filled)
}

fn private(path: &Path) -> io::Result<File> {
    OpenOptions::new().write(true).create_new(true).mode(0o600).open(path)
}

pub fn random_key() -> String {
    let mut bytes = [0u8; 32];
    OsRng.fill_bytes(&mut bytes);
    crate::blobs::hex(&bytes)
}

pub fn encrypt(key: &str, mut input: impl Read, output: &Path) -> io::Result<()> {
    let mut nonce = [0u8; 19];
    OsRng.fill_bytes(&mut nonce);
    let mut sealer = EncryptorBE32::from_aead(cipher(key)?, nonce.as_ref().into());
    let mut out = private(output)?;
    out.write_all(MAGIC)?;
    out.write_all(&nonce)?;
    let mut piece = vec![0u8; PIECE];
    let mut next = vec![0u8; PIECE];
    let mut size = read_full(&mut input, &mut piece)?;
    loop {
        let following = read_full(&mut input, &mut next)?;
        if following == 0 {
            let last = sealer.encrypt_last(&piece[..size]).map_err(|_| broken("cannot seal"))?;
            out.write_all(&last)?;
            return out.sync_all();
        }
        out.write_all(&sealer.encrypt_next(&piece[..size]).map_err(|_| broken("cannot seal"))?)?;
        std::mem::swap(&mut piece, &mut next);
        size = following;
    }
}

pub fn decrypt(key: &str, mut input: impl Read, output: &Path) -> io::Result<()> {
    let mut head = [0u8; 27];
    if read_full(&mut input, &mut head)? != head.len() || &head[..8] != MAGIC {
        return Err(broken("this is not a sealed file"));
    }
    let mut opener = DecryptorBE32::from_aead(cipher(key)?, head[8..].into());
    let mut out = private(output)?;
    let mut piece = vec![0u8; PIECE + TAG];
    let mut next = vec![0u8; PIECE + TAG];
    let mut size = read_full(&mut input, &mut piece)?;
    loop {
        let following = read_full(&mut input, &mut next)?;
        if following == 0 {
            let last = opener
                .decrypt_last(&piece[..size])
                .map_err(|_| broken("wrong key or damaged sealed file"))?;
            return out.write_all(&last);
        }
        let plain = opener
            .decrypt_next(&piece[..size])
            .map_err(|_| broken("wrong key or damaged sealed file"))?;
        out.write_all(&plain)?;
        std::mem::swap(&mut piece, &mut next);
        size = following;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sealed_files_open_only_with_their_key() {
        let dir = tempfile::tempdir().unwrap();
        for size in [0, 1, PIECE - 1, PIECE, PIECE + 1, 3 * PIECE] {
            let data: Vec<u8> = (0..size).map(|i| (i % 251) as u8).collect();
            let key = random_key();
            let sealed = dir.path().join(format!("s{size}"));
            encrypt(&key, &data[..], &sealed).unwrap();
            let opened = dir.path().join(format!("o{size}"));
            decrypt(&key, File::open(&sealed).unwrap(), &opened).unwrap();
            assert_eq!(std::fs::read(&opened).unwrap(), data);
            let wrong = dir.path().join(format!("w{size}"));
            assert!(decrypt(&random_key(), File::open(&sealed).unwrap(), &wrong).is_err());
        }
    }

    #[test]
    fn a_shortened_file_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let key = random_key();
        let sealed = dir.path().join("s");
        encrypt(&key, &vec![7u8; 2 * PIECE][..], &sealed).unwrap();
        let bytes = std::fs::read(&sealed).unwrap();
        let cut = &bytes[..27 + PIECE + TAG];
        assert!(decrypt(&key, cut, &dir.path().join("o")).is_err());
    }
}
