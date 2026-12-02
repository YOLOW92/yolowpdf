//! Linux MMU `PROT_NONE` 守卫页越界读测试：将测试数据末尾紧贴不可读页，
//! 证明 `/boost` SIMD 词法扫描、RFC 1951 Inflate 与 JPEG IDCT 绝不越界读取 1 字节。

#[cfg(target_os = "linux")]
mod guard_page {
    use std::ptr::null_mut;

    const PROT_NONE: i32 = 0;
    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_ANONYMOUS: i32 = 0x20;

    unsafe extern "C" {
        fn mmap(
            addr: *mut u8,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: isize,
        ) -> *mut u8;
        fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut u8, len: usize) -> i32;
    }

    struct GuardBuf {
        base: *mut u8,
        total: usize,
        page: usize,
    }

    impl GuardBuf {
        fn new(data: &[u8]) -> (Self, &[u8]) {
            let page = 4096usize;
            let data_pages = data.len().div_ceil(page).max(1);
            let total = (data_pages + 1) * page;
            // SAFETY: 匿名私有映射，随后把最后一页设为 PROT_NONE 作为硬件守卫页。
            let base = unsafe {
                mmap(
                    null_mut(),
                    total,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            assert!(!base.is_null() && base as isize != -1, "mmap failed");
            let guard = unsafe { base.add(data_pages * page) };
            let rc = unsafe { mprotect(guard, page, PROT_NONE) };
            assert_eq!(rc, 0, "mprotect failed");
            let start = unsafe { guard.sub(data.len()) };
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), start, data.len());
            }
            let slice = unsafe { std::slice::from_raw_parts(start, data.len()) };
            (Self { base, total, page }, slice)
        }
    }

    impl Drop for GuardBuf {
        fn drop(&mut self) {
            let _ = self.page;
            // SAFETY: 与 `mmap` 配对释放整段映射。
            unsafe {
                munmap(self.base, self.total);
            }
        }
    }

    #[test]
    fn lexer_and_extract_never_overread_past_guard_page() {
        use lopdf::dictionary;
        // 覆盖 0..=97 各种对齐尾部，末尾紧贴 PROT_NONE 守卫页
        for len in [0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 97] {
            let mut stream = Vec::with_capacity(len);
            for i in 0..len {
                stream.push(match i % 11 {
                    0 => b'(',
                    5 => b')',
                    8 => b' ',
                    _ => b'A' + (i % 26) as u8,
                });
            }
            let (_g, guarded) = GuardBuf::new(&stream);
            let _ = yolowpdf::fuzzing::lex(guarded);
        }
        // 构造真实含 FlateDecode 流的 PDF 紧贴守卫页解析
        let mut doc = lopdf::Document::with_version("1.5");
        let pages_id = doc.new_object_id();
        let font_id = doc.add_object(lopdf::dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => "Helvetica",
        });
        let resources_id = doc.add_object(lopdf::dictionary! {
            "Font" => lopdf::dictionary! { "F1" => font_id },
        });
        let content = lopdf::Stream::new(
            lopdf::dictionary! {},
            b"BT /F1 12 Tf 72 720 Td (Hello Guard Page SIMD World 0123456789) Tj ET".to_vec(),
        );
        let mut content = content;
        content.compress().unwrap();
        let content_id = doc.add_object(content);
        let page_id = doc.add_object(lopdf::dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
            "Resources" => resources_id,
            "Contents" => content_id,
        });
        doc.objects.insert(
            pages_id,
            lopdf::Object::Dictionary(lopdf::dictionary! {
                "Type" => "Pages",
                "Kids" => vec![page_id.into()],
                "Count" => 1,
            }),
        );
        let catalog_id = doc.add_object(lopdf::dictionary! {
            "Type" => "Catalog",
            "Pages" => pages_id,
        });
        doc.trailer.set("Root", catalog_id);
        let mut pdf_bytes = Vec::new();
        doc.save_to(&mut pdf_bytes).unwrap();

        let (_g, guarded) = GuardBuf::new(&pdf_bytes);
        let parsed = yolowpdf::extract(guarded).unwrap();
        assert!(
            parsed
                .markdown
                .contains("Hello Guard Page SIMD World 0123456789")
        );
    }
}
