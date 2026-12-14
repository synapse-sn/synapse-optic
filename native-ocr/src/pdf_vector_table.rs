//! 순수 정수(`Q4`: `1pt = 16`, `f32`/`f64` 0 Byte) PDF 벡터 선분·글리프 기하 위상 표 복원 엔진
//!
//! - 상위 파서의 손실형 표 조립을 우회하여 원시 PDF 그래픽 스트림의 수평선·수직선·배경 음영 사각형과
//!   유니코드 글리프 바운딩 박스를 직접 교차 해석합니다.
//! - 한국어 공공·통계·재무·법령 문서 특화:
//!   1) 좌·우 외곽 세로선이 열린 한컴/관보식 반개방형 표 및 3선 통계표 복원
//!   2) 한컴 균등배분 단음절 자간(`구   분`, `합   계`) 열 오분할 방어
//!   3) 다열 동시성 기반 무선 데이터 행 분할 vs 단일 셀 내부 줄바꿈(Soft-wrap) 보존
//!   4) 물리 벽 커버리지와 글리프 경계 횡단에 기반한 정밀 `rowspan`/`colspan` 및 계층 `<th>` 직사각형 격자 생성

use crate::config::{
    PDFV_ENDPOINT_GAP_Q4, PDFV_LINE_SNAP_TOL_Q4, PDFV_MAGIC, PDFV_MAX_PACKET_ITEMS,
    PDFV_MIN_SEG_LEN_Q4, PDFV_MIN_TABLE_HEIGHT_Q4, PDFV_MIN_TABLE_WIDTH_Q4, PDFV_Q4_ONE_PT,
    PDFV_THIN_RECT_MAX_Q4, PDFV_UNRULED_COL_GUTTER_Q4, PDFV_UNRULED_COL_MIN_WIDTH_Q4,
    PDFV_VERSION, PDFV_WALL_COVERAGE_PCT,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HSegQ4 {
    pub y: i32,
    pub x0: i32,
    pub x1: i32,
    pub stroke_w: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VSegQ4 {
    pub x: i32,
    pub y0: i32,
    pub y1: i32,
    pub stroke_w: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FillRectQ4 {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
    pub luma: i32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PdfGlyphQ4 {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
    pub font_q4: i32,
    pub is_bold: bool,
    pub text: String,
}

impl PdfGlyphQ4 {
    #[inline]
    pub fn cx(&self) -> i32 {
        (self.x0 + self.x1) / 2
    }

    #[inline]
    pub fn cy(&self) -> i32 {
        (self.y0 + self.y1) / 2
    }

    #[inline]
    pub fn width(&self) -> i32 {
        (self.x1 - self.x0).max(1)
    }

    #[inline]
    pub fn height(&self) -> i32 {
        (self.y1 - self.y0).max(PDFV_Q4_ONE_PT * 4)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReconstructedPdfTable {
    pub x0_q4: i32,
    pub y0_q4: i32,
    pub x1_q4: i32,
    pub y1_q4: i32,
    pub rows: usize,
    pub cols: usize,
    pub populated_cells: usize,
    pub ruled_score: u32,
    pub html: String,
}

#[derive(Debug, Clone)]
struct CellPlacement {
    row: usize,
    col: usize,
    rowspan: usize,
    colspan: usize,
    is_header: bool,
    is_shaded_header: bool,
    text: String,
}

fn read_i32_le(buf: &[u8], pos: &mut usize) -> Result<i32, &'static str> {
    if *pos + 4 > buf.len() {
        return Err("PDFV 패킷 길이가 부족합니다 (i32).");
    }
    let v = i32::from_le_bytes([buf[*pos], buf[*pos + 1], buf[*pos + 2], buf[*pos + 3]]);
    *pos += 4;
    Ok(v)
}

fn read_u32_le(buf: &[u8], pos: &mut usize) -> Result<u32, &'static str> {
    if *pos + 4 > buf.len() {
        return Err("PDFV 패킷 길이가 부족합니다 (u32).");
    }
    let v = u32::from_le_bytes([buf[*pos], buf[*pos + 1], buf[*pos + 2], buf[*pos + 3]]);
    *pos += 4;
    Ok(v)
}

/// 바이너리 `PDFV` 패킷을 역직렬화하여 페이지 내 모든 표를 순수 정수 기하로 복원합니다.
pub fn reconstruct_pdf_tables_from_packet(
    packet: &[u8],
) -> Result<Vec<ReconstructedPdfTable>, &'static str> {
    if packet.len() < 28 {
        return Err("PDFV 헤더 길이가 유효하지 않습니다.");
    }
    if &packet[0..4] != PDFV_MAGIC {
        return Err("PDFV 매직 시그니처가 일치하지 않습니다.");
    }
    let mut pos = 4usize;
    let ver = read_u32_le(packet, &mut pos)?;
    if ver != PDFV_VERSION {
        return Err("지원하지 않는 PDFV 패킷 버전입니다.");
    }
    let page_w_q4 = read_i32_le(packet, &mut pos)?;
    let page_h_q4 = read_i32_le(packet, &mut pos)?;
    if page_w_q4 <= 0 || page_h_q4 <= 0 {
        return Ok(Vec::new());
    }

    let h_count = read_u32_le(packet, &mut pos)? as usize;
    if h_count > PDFV_MAX_PACKET_ITEMS {
        return Err("PDFV 수평 선분 개수가 안전 상한을 초과했습니다.");
    }
    let mut h_segs = Vec::with_capacity(h_count);
    for _ in 0..h_count {
        let y = read_i32_le(packet, &mut pos)?;
        let a = read_i32_le(packet, &mut pos)?;
        let b = read_i32_le(packet, &mut pos)?;
        let sw = read_i32_le(packet, &mut pos)?.max(4);
        let (x0, x1) = if a <= b { (a, b) } else { (b, a) };
        if x1 - x0 >= PDFV_MIN_SEG_LEN_Q4 {
            h_segs.push(HSegQ4 {
                y,
                x0,
                x1,
                stroke_w: sw,
            });
        }
    }

    let v_count = read_u32_le(packet, &mut pos)? as usize;
    if v_count > PDFV_MAX_PACKET_ITEMS {
        return Err("PDFV 수직 선분 개수가 안전 상한을 초과했습니다.");
    }
    let mut v_segs = Vec::with_capacity(v_count);
    for _ in 0..v_count {
        let x = read_i32_le(packet, &mut pos)?;
        let a = read_i32_le(packet, &mut pos)?;
        let b = read_i32_le(packet, &mut pos)?;
        let sw = read_i32_le(packet, &mut pos)?.max(4);
        let (y0, y1) = if a <= b { (a, b) } else { (b, a) };
        if y1 - y0 >= PDFV_MIN_SEG_LEN_Q4 / 2 {
            v_segs.push(VSegQ4 {
                x,
                y0,
                y1,
                stroke_w: sw,
            });
        }
    }

    let rect_count = read_u32_le(packet, &mut pos)? as usize;
    if rect_count > PDFV_MAX_PACKET_ITEMS {
        return Err("PDFV 사각형 개수가 안전 상한을 초과했습니다.");
    }
    let mut fill_rects = Vec::with_capacity(rect_count);
    for _ in 0..rect_count {
        let rx0 = read_i32_le(packet, &mut pos)?;
        let ry0 = read_i32_le(packet, &mut pos)?;
        let rx1 = read_i32_le(packet, &mut pos)?;
        let ry1 = read_i32_le(packet, &mut pos)?;
        let luma = read_i32_le(packet, &mut pos)?;
        let (x0, x1) = if rx0 <= rx1 { (rx0, rx1) } else { (rx1, rx0) };
        let (y0, y1) = if ry0 <= ry1 { (ry0, ry1) } else { (ry1, ry0) };
        fill_rects.push(FillRectQ4 {
            x0,
            y0,
            x1,
            y1,
            luma,
        });
    }

    let glyph_count = read_u32_le(packet, &mut pos)? as usize;
    if glyph_count > PDFV_MAX_PACKET_ITEMS {
        return Err("PDFV 글리프 개수가 안전 상한을 초과했습니다.");
    }
    let mut glyphs = Vec::with_capacity(glyph_count);
    for _ in 0..glyph_count {
        let gx0 = read_i32_le(packet, &mut pos)?;
        let gy0 = read_i32_le(packet, &mut pos)?;
        let gx1 = read_i32_le(packet, &mut pos)?;
        let gy1 = read_i32_le(packet, &mut pos)?;
        let font_q4 = read_i32_le(packet, &mut pos)?.max(PDFV_Q4_ONE_PT * 5);
        let flags = read_u32_le(packet, &mut pos)?;
        let byte_len = read_u32_le(packet, &mut pos)? as usize;
        if pos + byte_len > packet.len() {
            return Err("PDFV 글리프 문자열 바이트 경계가 손상되었습니다.");
        }
        let text = match std::str::from_utf8(&packet[pos..pos + byte_len]) {
            Ok(s) => s.trim().to_string(),
            Err(_) => return Err("PDFV 글리프 UTF-8 인코딩이 유효하지 않습니다."),
        };
        pos += byte_len;
        if text.is_empty() {
            continue;
        }
        let (x0, x1) = if gx0 <= gx1 { (gx0, gx1) } else { (gx1, gx0) };
        let (y0, y1) = if gy0 <= gy1 { (gy0, gy1) } else { (gy1, gy0) };
        glyphs.push(PdfGlyphQ4 {
            x0,
            y0,
            x1: x1.max(x0 + 4),
            y1: y1.max(y0 + 16),
            font_q4,
            is_bold: (flags & 1) != 0,
            text,
        });
    }

    Ok(reconstruct_pdf_tables_q4(
        page_w_q4, page_h_q4, &h_segs, &v_segs, &fill_rects, &glyphs,
    ))
}

fn merge_h_segments(mut segs: Vec<HSegQ4>) -> Vec<HSegQ4> {
    if segs.is_empty() {
        return segs;
    }
    segs.sort_by_key(|s| (s.y, s.x0));
    let mut out: Vec<HSegQ4> = Vec::new();
    for s in segs {
        if let Some(m) = out.iter_mut().rev().take(12).find(|m| {
            (m.y - s.y).abs() <= PDFV_LINE_SNAP_TOL_Q4
                && !(s.x1 + PDFV_ENDPOINT_GAP_Q4 < m.x0 || s.x0 > m.x1 + PDFV_ENDPOINT_GAP_Q4)
        }) {
            let w_m = (m.x1 - m.x0).max(1) as i64;
            let w_s = (s.x1 - s.x0).max(1) as i64;
            m.y = (((m.y as i64) * w_m + (s.y as i64) * w_s) / (w_m + w_s)) as i32;
            m.x0 = m.x0.min(s.x0);
            m.x1 = m.x1.max(s.x1);
            m.stroke_w = m.stroke_w.max(s.stroke_w);
        } else {
            out.push(s);
        }
    }
    out
}

fn merge_v_segments(mut segs: Vec<VSegQ4>) -> Vec<VSegQ4> {
    if segs.is_empty() {
        return segs;
    }
    segs.sort_by_key(|s| (s.x, s.y0));
    let mut out: Vec<VSegQ4> = Vec::new();
    for s in segs {
        if let Some(m) = out.iter_mut().rev().take(12).find(|m| {
            (m.x - s.x).abs() <= PDFV_LINE_SNAP_TOL_Q4
                && !(s.y1 + PDFV_ENDPOINT_GAP_Q4 < m.y0 || s.y0 > m.y1 + PDFV_ENDPOINT_GAP_Q4)
        }) {
            let h_m = (m.y1 - m.y0).max(1) as i64;
            let h_s = (s.y1 - s.y0).max(1) as i64;
            m.x = (((m.x as i64) * h_m + (s.x as i64) * h_s) / (h_m + h_s)) as i32;
            m.y0 = m.y0.min(s.y0);
            m.y1 = m.y1.max(s.y1);
            m.stroke_w = m.stroke_w.max(s.stroke_w);
        } else {
            out.push(s);
        }
    }
    out
}

fn cluster_coords_q4(mut vals: Vec<i32>, tol_q4: i32) -> Vec<i32> {
    if vals.is_empty() {
        return vals;
    }
    vals.sort_unstable();
    let mut out = Vec::new();
    let mut sum = vals[0] as i64;
    let mut cnt = 1i64;
    let mut anchor = vals[0];
    for &v in &vals[1..] {
        if v - anchor <= tol_q4 {
            sum += v as i64;
            cnt += 1;
        } else {
            out.push(((sum + cnt / 2) / cnt) as i32);
            sum = v as i64;
            cnt = 1;
            anchor = v;
        }
    }
    out.push(((sum + cnt / 2) / cnt) as i32);
    out
}

fn has_v_wall_q4(v_segs: &[VSegQ4], x_line: i32, y_a: i32, y_b: i32) -> bool {
    let span = (y_b - y_a).max(0) as i64;
    if span == 0 {
        return false;
    }
    let tol = PDFV_LINE_SNAP_TOL_Q4 + 16;
    let mut covered = 0i64;
    for s in v_segs {
        if (s.x - x_line).abs() <= tol {
            let ov0 = s.y0.max(y_a);
            let ov1 = s.y1.min(y_b);
            if ov1 > ov0 {
                covered += (ov1 - ov0) as i64;
            }
        }
    }
    covered * 100 >= span * PDFV_WALL_COVERAGE_PCT
}

fn has_h_wall_q4(h_segs: &[HSegQ4], y_line: i32, x_a: i32, x_b: i32) -> bool {
    let span = (x_b - x_a).max(0) as i64;
    if span == 0 {
        return false;
    }
    let tol = PDFV_LINE_SNAP_TOL_Q4 + 16;
    let mut covered = 0i64;
    for s in h_segs {
        if (s.y - y_line).abs() <= tol {
            let ov0 = s.x0.max(x_a);
            let ov1 = s.x1.min(x_b);
            if ov1 > ov0 {
                covered += (ov1 - ov0) as i64;
            }
        }
    }
    covered * 100 >= span * PDFV_WALL_COVERAGE_PCT
}

fn is_single_hangul_syllable(s: &str) -> bool {
    let mut chars = s.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) => ('\u{AC00}'..='\u{D7A3}').contains(&c),
        _ => false,
    }
}

/// 한컴 HWP->PDF 변환 문서 특유의 균등배분 단음절(`"구" "분"`, `"사" "업" "비"`)을 열 분할 전에 단일 논리 토큰으로 결합
fn coalesce_spaced_hangul_glyphs(glyphs: &[PdfGlyphQ4]) -> Vec<PdfGlyphQ4> {
    if glyphs.len() < 2 {
        return glyphs.to_vec();
    }
    let mut sorted = glyphs.to_vec();
    sorted.sort_by_key(|g| (g.y0 / 24, g.x0));

    // 줄 단위 그룹핑 후 연속 단음절 등간격 결합
    let mut lines: Vec<Vec<PdfGlyphQ4>> = Vec::new();
    for g in sorted {
        if let Some(last_line) = lines.last_mut() {
            let ref_cy = last_line[0].cy();
            let ref_h = last_line[0].height().max(g.height());
            if (g.cy() - ref_cy).abs() * 100 <= ref_h * 52 {
                last_line.push(g);
                continue;
            }
        }
        lines.push(vec![g]);
    }

    let mut out = Vec::with_capacity(glyphs.len());
    for mut line in lines {
        line.sort_by_key(|g| g.x0);
        let mut i = 0usize;
        while i < line.len() {
            if !is_single_hangul_syllable(&line[i].text) {
                out.push(line[i].clone());
                i += 1;
                continue;
            }
            let mut j = i + 1;
            let mut gaps = Vec::new();
            while j < line.len() && is_single_hangul_syllable(&line[j].text) {
                let gap = line[j].x0 - line[j - 1].x1;
                let max_allow = line[j - 1].font_q4 * 12 / 5; // 2.4 * font_size
                if gap < -16 || gap > max_allow {
                    break;
                }
                gaps.push(gap);
                j += 1;
            }
            let run_len = j - i;
            let consistent = if run_len >= 2 {
                let min_g = *gaps.iter().min().unwrap_or(&0);
                let max_g = *gaps.iter().max().unwrap_or(&0);
                // 2글자 단음절("구 분", "비 고", "합 계")은 폭 대비 1.8배 이내, 3글자 이상은 등간격 편차 0.45em 이내일 때 결합
                if run_len == 2 {
                    max_g <= line[i].font_q4 * 9 / 5
                } else {
                    (max_g - min_g) <= line[i].font_q4 / 2
                }
            } else {
                false
            };

            if consistent {
                let mut merged_text = String::new();
                let mut x0 = line[i].x0;
                let mut y0 = line[i].y0;
                let mut x1 = line[i].x1;
                let mut y1 = line[i].y1;
                let mut font_q4 = line[i].font_q4;
                let mut is_bold = line[i].is_bold;
                for item in &line[i..j] {
                    merged_text.push_str(&item.text);
                    x0 = x0.min(item.x0);
                    y0 = y0.min(item.y0);
                    x1 = x1.max(item.x1);
                    y1 = y1.max(item.y1);
                    font_q4 = font_q4.max(item.font_q4);
                    is_bold = is_bold || item.is_bold;
                }
                out.push(PdfGlyphQ4 {
                    x0,
                    y0,
                    x1,
                    y1,
                    font_q4,
                    is_bold,
                    text: merged_text,
                });
                i = j;
            } else {
                out.push(line[i].clone());
                i += 1;
            }
        }
    }
    out
}

fn is_numeric_cell_text(s: &str) -> bool {
    let t = s.trim();
    if t.is_empty() {
        return false;
    }
    if t.chars()
        .all(|c| matches!(c, '-' | '–' | '—' | '·' | '.'))
    {
        return true;
    }
    let mut has_digit = false;
    for c in t.chars() {
        if c.is_ascii_digit() {
            has_digit = true;
        } else if ('\u{AC00}'..='\u{D7A3}').contains(&c) || c.is_ascii_alphabetic() {
            return false;
        }
    }
    has_digit
}

fn escape_html(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 8);
    for c in raw.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(c),
        }
    }
    out
}

fn join_cell_glyphs(cell_glyphs: &[&PdfGlyphQ4]) -> String {
    if cell_glyphs.is_empty() {
        return String::new();
    }
    let mut sorted = cell_glyphs.to_vec();
    sorted.sort_by_key(|g| (g.cy(), g.x0));

    let mut lines: Vec<Vec<&PdfGlyphQ4>> = Vec::new();
    for g in sorted {
        if let Some(last) = lines.last_mut() {
            let ref_cy = last[0].cy();
            let ref_h = last[0].height().max(g.height());
            if (g.cy() - ref_cy).abs() * 100 <= ref_h * 54 {
                last.push(g);
                continue;
            }
        }
        lines.push(vec![g]);
    }

    let mut line_strs = Vec::with_capacity(lines.len());
    for mut ln in lines {
        ln.sort_by_key(|g| g.x0);
        let mut s = String::new();
        for (idx, g) in ln.iter().enumerate() {
            if idx > 0 {
                let prev = ln[idx - 1];
                let gap = g.x0 - prev.x1;
                let min_space = prev.font_q4.min(g.font_q4) * 24 / 100; // 0.24em
                let prev_ends_num_punct = prev
                    .text
                    .chars()
                    .last()
                    .map(|c| matches!(c, ',' | '.' | '(' | '[' | '「' | '『' | '-' | '~'))
                    .unwrap_or(false);
                let curr_starts_punct = g
                    .text
                    .chars()
                    .next()
                    .map(|c| matches!(c, ',' | '.' | ')' | ']' | '%' | '」' | '』'))
                    .unwrap_or(false);
                if gap >= min_space && !(prev_ends_num_punct && gap < prev.font_q4 / 2) && !curr_starts_punct {
                    s.push(' ');
                }
            }
            s.push_str(g.text.trim());
        }
        let trimmed = s.split_whitespace().collect::<Vec<_>>().join(" ");
        if !trimmed.is_empty() {
            line_strs.push(trimmed);
        }
    }
    line_strs.join(" ")
}

/// 글리프들을 Y-줄 밴드들로 클러스터링 (`(band_y0, band_y1, Vec<&PdfGlyphQ4>)`)
fn group_glyphs_into_y_bands<'a>(
    glyphs: &[&'a PdfGlyphQ4],
) -> Vec<(i32, i32, Vec<&'a PdfGlyphQ4>)> {
    if glyphs.is_empty() {
        return Vec::new();
    }
    let mut sorted = glyphs.to_vec();
    sorted.sort_by_key(|g| (g.cy(), g.x0));
    let mut bands: Vec<(i32, i32, Vec<&'a PdfGlyphQ4>)> = Vec::new();
    for g in sorted {
        if let Some(last) = bands.last_mut() {
            let band_cy = (last.0 + last.1) / 2;
            let ref_h = (last.1 - last.0).max(g.height());
            if (g.cy() - band_cy).abs() * 100 <= ref_h * 52 {
                last.0 = last.0.min(g.y0);
                last.1 = last.1.max(g.y1);
                last.2.push(g);
                continue;
            }
        }
        bands.push((g.y0, g.y1, vec![g]));
    }
    bands
}

#[allow(clippy::too_many_arguments)]
fn build_single_table_from_cluster(
    page_w_q4: i32,
    page_h_q4: i32,
    comp_h: &[HSegQ4],
    comp_v: &[VSegQ4],
    shaded_rects: &[FillRectQ4],
    all_glyphs: &[PdfGlyphQ4],
    is_three_line_mode: bool,
) -> Option<ReconstructedPdfTable> {
    let min_hx0 = comp_h.iter().map(|s| s.x0).min()?;
    let max_hx1 = comp_h.iter().map(|s| s.x1).max()?;
    let raw_w = max_hx1 - min_hx0;
    if raw_w < PDFV_MIN_TABLE_WIDTH_Q4 {
        return None;
    }

    let major_hs: Vec<HSegQ4> = comp_h
        .iter()
        .copied()
        .filter(|s| (s.x1 - s.x0) * 2 >= raw_w)
        .collect();
    let span_x0 = if major_hs.is_empty() {
        min_hx0
    } else {
        major_hs.iter().map(|s| s.x0).min().unwrap_or(min_hx0)
    };
    let span_x1 = if major_hs.is_empty() {
        max_hx1
    } else {
        major_hs.iter().map(|s| s.x1).max().unwrap_or(max_hx1)
    };
    if span_x1 - span_x0 < PDFV_MIN_TABLE_WIDTH_Q4 {
        return None;
    }

    let mut rows_y = cluster_coords_q4(
        comp_h.iter().map(|s| s.y).collect(),
        PDFV_LINE_SNAP_TOL_Q4 + 12,
    );
    if rows_y.len() < 2 {
        return None;
    }
    let tbl_y0 = rows_y[0];
    let tbl_y1 = *rows_y.last()?;
    let tbl_h = tbl_y1 - tbl_y0;
    if tbl_h < PDFV_MIN_TABLE_HEIGHT_Q4 {
        return None;
    }

    // 페이지 외곽 전체를 감싸는 단순 장식 테두리 프레임 배제
    if (span_x1 - span_x0) * 100 >= page_w_q4 * 90
        && tbl_h * 100 >= page_h_q4 * 86
        && rows_y.len() <= 3
        && comp_v.len() <= 3
    {
        return None;
    }

    let mut cols_x = cluster_coords_q4(
        comp_v
            .iter()
            .filter(|v| v.x >= span_x0 - 48 && v.x <= span_x1 + 48)
            .map(|v| v.x)
            .collect(),
        PDFV_LINE_SNAP_TOL_Q4 + 12,
    );
    if cols_x.is_empty() || cols_x[0] > span_x0 + PDFV_Q4_ONE_PT * 10 {
        cols_x.insert(0, span_x0);
    } else {
        cols_x[0] = cols_x[0].min(span_x0);
    }
    if *cols_x.last().unwrap() + PDFV_Q4_ONE_PT * 10 < span_x1 {
        cols_x.push(span_x1);
    } else if let Some(last) = cols_x.last_mut() {
        *last = (*last).max(span_x1);
    }

    // 표 내부 글리프 수집 (미세 경계 여백 3pt 허용)
    let pad = PDFV_Q4_ONE_PT * 3;
    let region_glyphs: Vec<&PdfGlyphQ4> = all_glyphs
        .iter()
        .filter(|g| {
            let cx = g.cx();
            let cy = g.cy();
            cx >= span_x0 - pad && cx <= span_x1 + pad && cy >= tbl_y0 - pad && cy <= tbl_y1 + pad
        })
        .collect();
    if region_glyphs.len() < 3 {
        return None;
    }

    // 1) 글리프 X-협곡 기반 무선 열(`inferred_vcols`) 정밀 추론
    let body_start_y = if rows_y.len() >= 3 { rows_y[1] } else { tbl_y0 };
    let mut inferred_vcols: Vec<i32> = Vec::new();
    let existing_cols = cols_x.clone();
    for ck in 0..(existing_cols.len() - 1) {
        let cx0 = existing_cols[ck];
        let cx1 = existing_cols[ck + 1];
        let seg_w = cx1 - cx0;
        if seg_w < PDFV_UNRULED_COL_MIN_WIDTH_Q4 {
            continue;
        }

        // 좌·우 모두 물리 수직 실선이고 모든 행이 가로 실선으로 닫힌 완전 유선 격자 열은 서술형 문장 보호
        let left_walled = !is_three_line_mode && has_v_wall_q4(comp_v, cx0, body_start_y, tbl_y1);
        let right_walled = !is_three_line_mode && has_v_wall_q4(comp_v, cx1, body_start_y, tbl_y1);
        let all_rows_walled = !is_three_line_mode
            && rows_y.len() >= 5
            && (1..rows_y.len() - 1).all(|r| {
                (rows_y[r + 1] - rows_y[r]) < PDFV_Q4_ONE_PT * 34
                    && has_h_wall_q4(comp_h, rows_y[r + 1], cx0, cx1)
            });
        if left_walled && right_walled && all_rows_walled {
            continue;
        }

        let sub_glyphs: Vec<&PdfGlyphQ4> = region_glyphs
            .iter()
            .copied()
            .filter(|g| g.cx() > cx0 + 16 && g.cx() < cx1 - 16 && g.cy() > body_start_y + 8)
            .collect();
        let bands = group_glyphs_into_y_bands(&sub_glyphs);
        if bands.len() < 2 {
            continue;
        }

        // 1pt(16 Q4) 해상도 X 점유 히스토그램
        let bins = ((seg_w / PDFV_Q4_ONE_PT) as usize).max(8);
        let mut x_occ = vec![0u32; bins];
        for &(_, _, ref bg) in &bands {
            // 한 줄에 토큰이 2개 이상인 밴드 위주로 열 경계 탐색 (전폭 소제목/단일 문장 간섭 최소화)
            if bg.len() < 2 && bands.len() >= 4 {
                continue;
            }
            for g in bg {
                let b0 = (((g.x0 - cx0).max(0) / PDFV_Q4_ONE_PT) as usize).min(bins - 1);
                let b1 = (((g.x1 - cx0).max(0) / PDFV_Q4_ONE_PT) as usize).min(bins - 1);
                for b in b0..=b1 {
                    x_occ[b] += 1;
                }
            }
        }

        let min_gutter_bins = (PDFV_UNRULED_COL_GUTTER_Q4 / PDFV_Q4_ONE_PT).max(4) as usize;
        let edge_guard = 8usize.min(bins / 6);
        let mut bi = edge_guard;
        let mut prev_split_x = cx0;
        while bi + edge_guard < bins {
            if x_occ[bi] == 0 {
                let gs = bi;
                while bi + edge_guard < bins && x_occ[bi] == 0 {
                    bi += 1;
                }
                if bi - gs >= min_gutter_bins {
                    let cand_x = cx0 + (((gs + bi) as i32) * PDFV_Q4_ONE_PT) / 2;
                    // 실제 줄 밴드에서 cand_x 좌·우 동시 점유 검증
                    let mut active_b = 0usize;
                    let mut both_b = 0usize;
                    for &(_, _, ref bg) in &bands {
                        let has_l = bg.iter().any(|g| g.x1 <= cand_x + 16 && g.x0 >= prev_split_x - 8);
                        let has_r = bg.iter().any(|g| g.x0 >= cand_x - 16);
                        if has_l || has_r {
                            active_b += 1;
                            if has_l && has_r {
                                both_b += 1;
                            }
                        }
                    }
                    if both_b >= 2 && active_b > 0 && both_b * 100 >= active_b * 55 {
                        inferred_vcols.push(cand_x);
                        prev_split_x = cand_x;
                    }
                }
            } else {
                bi += 1;
            }
        }
    }

    if !inferred_vcols.is_empty() {
        cols_x.extend(inferred_vcols.iter().copied());
        cols_x = cluster_coords_q4(cols_x, PDFV_LINE_SNAP_TOL_Q4 + 12);
    }
    if cols_x.len() < 3 {
        // 최소 2열(경계 3개) 미만이면 유효한 다열 표가 아님
        return None;
    }

    // 2) 다열 동시성 기반 무선 행(`inferred_hrows`) 분할 — 단일 셀 내부 줄바꿈(Soft-Wrap) 보존!
    let mut inferred_hrows: Vec<i32> = Vec::new();
    let num_cols_pre = cols_x.len() - 1;
    let col_of_x = |cx: i32| -> usize {
        for c in 0..num_cols_pre {
            if cx <= cols_x[c + 1] {
                return c;
            }
        }
        num_cols_pre - 1
    };

    for r in 0..(rows_y.len() - 1) {
        let ry0 = rows_y[r];
        let ry1 = rows_y[r + 1];
        if ry1 - ry0 < PDFV_Q4_ONE_PT * 22 {
            continue;
        }
        let band_glyphs: Vec<&PdfGlyphQ4> = region_glyphs
            .iter()
            .copied()
            .filter(|g| g.cy() > ry0 + 8 && g.cy() < ry1 - 8)
            .collect();
        let y_bands = group_glyphs_into_y_bands(&band_glyphs);
        if y_bands.len() < 2 {
            continue;
        }

        // 헤더 첫 구간(r == 0 && rows_y.len() >= 3)은 물리 실선 없이 줄바꿈된 제목일 확률이 높으므로 보수적 기준 적용
        let is_top_header_band = r == 0 && rows_y.len() >= 3;
        let mut accum_cols = vec![false; num_cols_pre];
        let mut accum_numeric_cols = vec![false; num_cols_pre];
        let mut prev_band_y1 = y_bands[0].1;
        let mut prev_band_h = (y_bands[0].1 - y_bands[0].0).max(PDFV_Q4_ONE_PT * 8);
        for g in &y_bands[0].2 {
            let c = col_of_x(g.cx());
            accum_cols[c] = true;
            if is_numeric_cell_text(&g.text) {
                accum_numeric_cols[c] = true;
            }
        }

        for &(by0, by1, ref bg) in &y_bands[1..] {
            let mut next_cols = vec![false; num_cols_pre];
            let mut next_numeric_cols = vec![false; num_cols_pre];
            for g in bg {
                let c = col_of_x(g.cx());
                next_cols[c] = true;
                if is_numeric_cell_text(&g.text) {
                    next_numeric_cols[c] = true;
                }
            }

            let mut both_occupied_cols = 0usize;
            let mut both_numeric_cols = 0usize;
            for c in 0..num_cols_pre {
                if accum_cols[c] && next_cols[c] {
                    both_occupied_cols += 1;
                }
                if accum_numeric_cols[c] && next_numeric_cols[c] {
                    both_numeric_cols += 1;
                }
            }
            let next_total_cols = next_cols.iter().filter(|&&v| v).count();
            let gap_y = by0 - prev_band_y1;

            // 분할 판정:
            // - 일반 본문 대역: 2개 이상의 열에서 동시에 새 항목이 등장하거나, 수치 열에서 독립 수치가 연속 등장할 때 분할
            // - 오직 1개 열에만 줄이 이어지고 나머지 열이 비어 있으면 Soft-Wrap 줄바꿈이므로 단일 셀로 유지!
            let should_split = if is_top_header_band {
                both_occupied_cols >= 2 && gap_y * 100 >= prev_band_h * 35
            } else {
                (both_occupied_cols >= 2 && gap_y >= -8)
                    || (both_numeric_cols >= 1 && next_total_cols >= 2 && gap_y >= 0)
                    || (gap_y * 100 >= prev_band_h * 95 && next_total_cols >= 1)
            };

            if should_split {
                let mid_y = (prev_band_y1 + by0) / 2;
                if mid_y > ry0 + PDFV_Q4_ONE_PT * 8 && mid_y < ry1 - PDFV_Q4_ONE_PT * 8 {
                    inferred_hrows.push(mid_y);
                    accum_cols = next_cols;
                    accum_numeric_cols = next_numeric_cols;
                }
            } else {
                for c in 0..num_cols_pre {
                    accum_cols[c] |= next_cols[c];
                    accum_numeric_cols[c] |= next_numeric_cols[c];
                }
            }
            prev_band_y1 = by1;
            prev_band_h = (by1 - by0).max(PDFV_Q4_ONE_PT * 8);
        }
    }

    if !inferred_hrows.is_empty() {
        rows_y.extend(inferred_hrows.iter().copied());
        rows_y = cluster_coords_q4(rows_y, PDFV_LINE_SNAP_TOL_Q4 + 8);
    }
    if rows_y.len() < 3 {
        return None;
    }

    // 3) 2D 위상 `colspan` / `rowspan` 솔버
    let num_rows = rows_y.len() - 1;
    let num_cols = cols_x.len() - 1;
    let mut used = vec![false; num_rows * num_cols];
    let mut placements: Vec<CellPlacement> = Vec::new();

    // 기본 단위 셀 `(r, c)` 내부에 중심이 놓인 독립 글리프 유무 사전 계산
    let mut base_cell_has_glyph = vec![false; num_rows * num_cols];
    for r in 0..num_rows {
        let ry0 = rows_y[r];
        let ry1 = rows_y[r + 1];
        for c in 0..num_cols {
            let cx0 = cols_x[c];
            let cx1 = cols_x[c + 1];
            base_cell_has_glyph[r * num_cols + c] = region_glyphs.iter().any(|g| {
                let gx = g.cx();
                let gy = g.cy();
                gx >= cx0 + 8 && gx <= cx1 - 8 && gy >= ry0 + 6 && gy <= ry1 - 6
            });
        }
    }

    // 각 수평 행 경계 `rows_y[rb]`마다 최소 1개 이상의 열에 물리 수평 실선이 존재하는지 사전 계산
    let mut row_boundary_has_any_h_wall = vec![false; rows_y.len()];
    for rb in 1..num_rows {
        let by = rows_y[rb];
        row_boundary_has_any_h_wall[rb] = !is_three_line_mode
            && (0..num_cols).any(|cc| has_h_wall_q4(comp_h, by, cols_x[cc], cols_x[cc + 1]));
    }

    for r in 0..num_rows {
        let ry0 = rows_y[r];
        let ry1 = rows_y[r + 1];
        let row_has_any_v_wall = !is_three_line_mode
            && (1..num_cols).any(|k| has_v_wall_q4(comp_v, cols_x[k], ry0, ry1));

        for c in 0..num_cols {
            if used[r * num_cols + c] {
                continue;
            }

            let mut colspan = 1usize;
            while c + colspan < num_cols {
                let next_c = c + colspan;
                let bx = cols_x[next_c];
                let is_virtual_col = inferred_vcols
                    .iter()
                    .any(|&vx| (vx - bx).abs() <= PDFV_LINE_SNAP_TOL_Q4 + 16);

                if !is_three_line_mode && has_v_wall_q4(comp_v, bx, ry0, ry1) {
                    break;
                }

                // 글리프가 실제로 경계선 bx를 가로지르는지 검사
                let glyph_crosses = region_glyphs.iter().any(|g| {
                    g.cy() >= ry0 + 4
                        && g.cy() <= ry1 - 4
                        && g.x0 < bx - PDFV_Q4_ONE_PT * 2
                        && g.x1 > bx + PDFV_Q4_ONE_PT * 2
                });

                if glyph_crosses {
                    colspan += 1;
                } else if !is_virtual_col
                    && !is_three_line_mode
                    && row_has_any_v_wall
                    && !base_cell_has_glyph[r * num_cols + next_c]
                    && base_cell_has_glyph[r * num_cols + c]
                {
                    // 같은 행의 다른 열에는 수직 실선이 있으나 이 경계만 수직 실선이 생략되었고,
                    // 옆 칸에 별도 독립 값이 없을 때만 병합(예: 좌측 정렬된 '합 계' colspan=2)으로 확장
                    colspan += 1;
                } else {
                    break;
                }
            }

            let cx0 = cols_x[c];
            let cx1 = cols_x[c + colspan];
            let mut rowspan = 1usize;
            if !is_three_line_mode {
                'row_loop: while r + rowspan < num_rows {
                    let next_r = r + rowspan;
                    let by = rows_y[next_r];
                    let is_virtual_row = inferred_hrows
                        .iter()
                        .any(|&vy| (vy - by).abs() <= PDFV_LINE_SNAP_TOL_Q4 + 16);
                    if is_virtual_row {
                        break 'row_loop;
                    }
                    for cc in c..(c + colspan) {
                        if has_h_wall_q4(comp_h, by, cols_x[cc], cols_x[cc + 1]) {
                            break 'row_loop;
                        }
                    }

                    // 글리프가 수평 경계선 `by` 자체에 걸쳐 있는지(수직 중앙 배치 병합 셀) 확인
                    let glyph_straddles_y = region_glyphs.iter().any(|g| {
                        g.cx() >= cx0 + 6
                            && g.cx() <= cx1 - 6
                            && g.y0 < by - PDFV_Q4_ONE_PT
                            && g.y1 > by + PDFV_Q4_ONE_PT
                    });

                    if !glyph_straddles_y {
                        // 같은 행 경계 `by`의 다른 열에는 물리 수평 실선이 존재하는데 현재 열만 수평선이 끊긴 경우가 아니면 병합 금지
                        if !row_boundary_has_any_h_wall[next_r] {
                            break 'row_loop;
                        }
                        // 현재 칸과 아래 칸 모두 이미 각각 독립된 글리프를 보유하고 있으면 다행 데이터이지 세로 병합이 아님
                        let cur_has = (c..c + colspan).any(|cc| base_cell_has_glyph[r * num_cols + cc]);
                        let nxt_has = (c..c + colspan).any(|cc| base_cell_has_glyph[next_r * num_cols + cc]);
                        if cur_has && nxt_has {
                            break 'row_loop;
                        }
                    }

                    let next_ry1 = rows_y[next_r + 1];
                    let side_supported = (c == 0 || has_v_wall_q4(comp_v, cx0, ry0, next_ry1))
                        && (c + colspan == num_cols || has_v_wall_q4(comp_v, cx1, ry0, next_ry1));
                    if !side_supported {
                        break 'row_loop;
                    }
                    rowspan += 1;
                }
            }

            for dr in 0..rowspan {
                for dc in 0..colspan {
                    used[(r + dr) * num_cols + (c + dc)] = true;
                }
            }

            let ry_end = rows_y[r + rowspan];
            let cell_glyphs: Vec<&PdfGlyphQ4> = region_glyphs
                .iter()
                .copied()
                .filter(|g| {
                    let gx = g.cx();
                    let gy = g.cy();
                    gx >= cx0 - 16 && gx <= cx1 + 16 && gy >= ry0 - 12 && gy <= ry_end + 12
                })
                .collect();
            let text = join_cell_glyphs(&cell_glyphs);

            let cell_area = ((cx1 - cx0).max(1) as i64) * ((ry_end - ry0).max(1) as i64);
            let is_shaded_header = shaded_rects.iter().any(|sr| {
                if sr.luma > 246 {
                    return false;
                }
                let ox0 = sr.x0.max(cx0);
                let oy0 = sr.y0.max(ry0);
                let ox1 = sr.x1.min(cx1);
                let oy1 = sr.y1.min(ry_end);
                if ox1 <= ox0 || oy1 <= oy0 {
                    return false;
                }
                let inter = ((ox1 - ox0) as i64) * ((oy1 - oy0) as i64);
                inter * 100 >= cell_area * 55
            });

            placements.push(CellPlacement {
                row: r,
                col: c,
                rowspan,
                colspan,
                is_header: r == 0,
                is_shaded_header,
                text,
            });
        }
    }

    // 4) 100% 비어 있는 순수 유령 행·열 압축 정리
    let mut row_has_text = vec![false; num_rows];
    let mut col_has_text = vec![false; num_cols];
    let mut populated_cells = 0usize;
    for p in &placements {
        if !p.text.is_empty() {
            populated_cells += 1;
            for dr in 0..p.rowspan {
                row_has_text[p.row + dr] = true;
            }
            for dc in 0..p.colspan {
                col_has_text[p.col + dc] = true;
            }
        }
    }
    let active_rows: Vec<usize> = (0..num_rows).filter(|&r| row_has_text[r]).collect();
    let active_cols: Vec<usize> = (0..num_cols).filter(|&c| col_has_text[c]).collect();
    if active_rows.len() < 2 || active_cols.len() < 2 || populated_cells < 3 {
        return None;
    }

    let mut row_remap = vec![None; num_rows];
    for (nr, &or) in active_rows.iter().enumerate() {
        row_remap[or] = Some(nr);
    }
    let mut col_remap = vec![None; num_cols];
    for (nc, &oc) in active_cols.iter().enumerate() {
        col_remap[oc] = Some(nc);
    }

    let final_rows = active_rows.len();
    let final_cols = active_cols.len();
    let mut remapped: Vec<CellPlacement> = Vec::with_capacity(placements.len());
    for p in placements {
        let mut r_list = Vec::new();
        for dr in 0..p.rowspan {
            if let Some(nr) = row_remap[p.row + dr] {
                r_list.push(nr);
            }
        }
        let mut c_list = Vec::new();
        for dc in 0..p.colspan {
            if let Some(nc) = col_remap[p.col + dc] {
                c_list.push(nc);
            }
        }
        if r_list.is_empty() || c_list.is_empty() {
            continue;
        }
        remapped.push(CellPlacement {
            row: r_list[0],
            col: c_list[0],
            rowspan: r_list.len(),
            colspan: c_list.len(),
            is_header: p.is_header,
            is_shaded_header: p.is_shaded_header,
            text: p.text,
        });
    }

    // 5) 다단 상단 헤더(`header_end_row`) 및 계층 좌측 스텁(`col=0..2`) `<th>` 승격
    let mut header_end_row = 1usize;
    for p in &remapped {
        if p.row == 0 && p.rowspan > 1 {
            header_end_row = header_end_row.max(p.rowspan);
        }
    }
    if header_end_row == 1 && final_rows >= 3 {
        let row1_cells: Vec<&CellPlacement> = remapped.iter().filter(|p| p.row == 1).collect();
        let row1_shaded = !row1_cells.is_empty()
            && row1_cells.iter().filter(|p| p.is_shaded_header).count() * 2 >= row1_cells.len();
        let row1_all_labels = !row1_cells.is_empty()
            && row1_cells
                .iter()
                .all(|p| !p.text.is_empty() && !is_numeric_cell_text(&p.text));
        let row2_has_num = remapped
            .iter()
            .any(|p| p.row == 2 && is_numeric_cell_text(&p.text));
        if row1_shaded || (row1_all_labels && row2_has_num) {
            header_end_row = 2;
        }
    }
    header_end_row = header_end_row.min(final_rows.saturating_sub(1).max(1));

    let body_col0: Vec<&CellPlacement> = remapped
        .iter()
        .filter(|p| p.row >= header_end_row && p.col == 0 && !p.text.is_empty())
        .collect();
    let promote_col0 = !body_col0.is_empty()
        && body_col0
            .iter()
            .filter(|p| !is_numeric_cell_text(&p.text))
            .count()
            * 5
            >= body_col0.len() * 4;
    let col0_has_group_span = body_col0.iter().any(|p| p.rowspan >= 2);

    let body_col1: Vec<&CellPlacement> = remapped
        .iter()
        .filter(|p| p.row >= header_end_row && p.col == 1 && !p.text.is_empty())
        .collect();
    let promote_col1 = promote_col0
        && final_cols >= 3
        && col0_has_group_span
        && !body_col1.is_empty()
        && body_col1
            .iter()
            .filter(|p| !is_numeric_cell_text(&p.text))
            .count()
            * 5
            >= body_col1.len() * 4;

    for p in &mut remapped {
        if p.row < header_end_row {
            p.is_header = true;
        } else if p.col == 0 && promote_col0 && !is_numeric_cell_text(&p.text) {
            p.is_header = true;
        } else if p.col == 1 && promote_col1 && !is_numeric_cell_text(&p.text) {
            p.is_header = true;
        }
    }

    // 6) 충돌·누락 0건 완전 직사각형 HTML `<table>` 직렬화
    let html = serialize_watertight_html(&remapped, final_rows, final_cols, header_end_row);
    let ruled_score = (comp_h.len() * 10 + comp_v.len() * 12) as u32;

    Some(ReconstructedPdfTable {
        x0_q4: span_x0,
        y0_q4: tbl_y0,
        x1_q4: span_x1,
        y1_q4: tbl_y1,
        rows: final_rows,
        cols: final_cols,
        populated_cells,
        ruled_score,
        html,
    })
}

fn serialize_watertight_html(
    cells: &[CellPlacement],
    num_rows: usize,
    num_cols: usize,
    header_end_row: usize,
) -> String {
    let mut occ: Vec<Vec<Option<usize>>> = vec![vec![None; num_cols]; num_rows];
    let mut sorted_indices: Vec<usize> = (0..cells.len()).collect();
    sorted_indices.sort_by_key(|&i| (cells[i].row, cells[i].col));

    let mut clean: Vec<CellPlacement> = Vec::with_capacity(cells.len());
    for idx in sorted_indices {
        let p = &cells[idx];
        if p.row >= num_rows || p.col >= num_cols || occ[p.row][p.col].is_some() {
            continue;
        }
        let mut max_cs = 0usize;
        while p.col + max_cs < num_cols && max_cs < p.colspan && occ[p.row][p.col + max_cs].is_none()
        {
            max_cs += 1;
        }
        let cs = max_cs.max(1);
        let mut max_rs = 1usize;
        while p.row + max_rs < num_rows && max_rs < p.rowspan {
            if (0..cs).all(|dc| occ[p.row + max_rs][p.col + dc].is_none()) {
                max_rs += 1;
            } else {
                break;
            }
        }
        let cid = clean.len();
        for dr in 0..max_rs {
            for dc in 0..cs {
                occ[p.row + dr][p.col + dc] = Some(cid);
            }
        }
        clean.push(CellPlacement {
            row: p.row,
            col: p.col,
            rowspan: max_rs,
            colspan: cs,
            is_header: p.is_header,
            is_shaded_header: p.is_shaded_header,
            text: p.text.clone(),
        });
    }

    let mut thead_trs = Vec::new();
    let mut tbody_trs = Vec::new();
    for r in 0..num_rows {
        let mut tr = String::from("<tr>");
        let mut c = 0usize;
        while c < num_cols {
            match occ[r][c] {
                None => {
                    let tag = if r < header_end_row { "th" } else { "td" };
                    tr.push('<');
                    tr.push_str(tag);
                    tr.push_str("></");
                    tr.push_str(tag);
                    tr.push('>');
                    c += 1;
                }
                Some(cid) => {
                    let cell = &clean[cid];
                    if cell.row == r && cell.col == c {
                        let tag = if cell.is_header { "th" } else { "td" };
                        tr.push('<');
                        tr.push_str(tag);
                        if cell.rowspan > 1 {
                            tr.push_str(&format!(" rowspan=\"{}\"", cell.rowspan));
                        }
                        if cell.colspan > 1 {
                            tr.push_str(&format!(" colspan=\"{}\"", cell.colspan));
                        }
                        tr.push('>');
                        tr.push_str(&escape_html(&cell.text));
                        tr.push_str("</");
                        tr.push_str(tag);
                        tr.push('>');
                        c += cell.colspan;
                    } else {
                        c += 1;
                    }
                }
            }
        }
        tr.push_str("</tr>");
        if r < header_end_row {
            thead_trs.push(tr);
        } else {
            tbody_trs.push(tr);
        }
    }

    let mut html = String::from("<table border=\"1\">");
    if !thead_trs.is_empty() {
        html.push_str("<thead>");
        for tr in &thead_trs {
            html.push_str(tr);
        }
        html.push_str("</thead>");
    }
    if !tbody_trs.is_empty() {
        html.push_str("<tbody>");
        for tr in &tbody_trs {
            html.push_str(tr);
        }
        html.push_str("</tbody>");
    }
    html.push_str("</table>");
    html
}

/// 페이지의 원시 벡터 선분·음영 사각형·글리프 좌표를 교차 해석하여 복원된 HTML 표 목록을 반환합니다.
pub fn reconstruct_pdf_tables_q4(
    page_w_q4: i32,
    page_h_q4: i32,
    raw_h_segs: &[HSegQ4],
    raw_v_segs: &[VSegQ4],
    fill_rects: &[FillRectQ4],
    raw_glyphs: &[PdfGlyphQ4],
) -> Vec<ReconstructedPdfTable> {
    if raw_glyphs.len() < 3 {
        return Vec::new();
    }

    let mut h_candidates = raw_h_segs.to_vec();
    let mut v_candidates = raw_v_segs.to_vec();
    let mut shaded_boxes = Vec::new();

    // 얇은 채움 사각형은 실선으로 승격하고, 셀 배경 음영 사각형은 보조 경계 및 헤더 음영으로 분류
    for r in fill_rects {
        let rw = r.x1 - r.x0;
        let rh = r.y1 - r.y0;
        if rw <= 0 || rh <= 0 {
            continue;
        }
        if rh <= PDFV_THIN_RECT_MAX_Q4 && rw >= PDFV_MIN_SEG_LEN_Q4 && r.luma <= 240 {
            h_candidates.push(HSegQ4 {
                y: (r.y0 + r.y1) / 2,
                x0: r.x0,
                x1: r.x1,
                stroke_w: rh.max(4),
            });
        } else if rw <= PDFV_THIN_RECT_MAX_Q4 && rh >= PDFV_MIN_SEG_LEN_Q4 / 2 && r.luma <= 240 {
            v_candidates.push(VSegQ4 {
                x: (r.x0 + r.x1) / 2,
                y0: r.y0,
                y1: r.y1,
                stroke_w: rw.max(4),
            });
        } else if rw >= PDFV_Q4_ONE_PT * 18 && rh >= PDFV_Q4_ONE_PT * 8 && r.luma <= 248 {
            shaded_boxes.push(*r);
        }
    }

    let h_segs = merge_h_segments(h_candidates);
    let v_segs = merge_v_segments(v_candidates);
    if h_segs.len() < 2 {
        return Vec::new();
    }

    let glyphs = coalesce_spaced_hangul_glyphs(raw_glyphs);
    let mut tables: Vec<ReconstructedPdfTable> = Vec::new();
    let mut h_used = vec![false; h_segs.len()];
    let mut v_used = vec![false; v_segs.len()];
    let cross_tol = PDFV_ENDPOINT_GAP_Q4;

    // 1단계: 수평선-수직선 교차 연결 요소(유선 및 반개방형 표) 복원
    for h_start in 0..h_segs.len() {
        if h_used[h_start] {
            continue;
        }
        let mut comp_h_idx = Vec::new();
        let mut comp_v_idx = Vec::new();
        let mut stack_h = vec![h_start];
        let mut stack_v = Vec::new();
        h_used[h_start] = true;

        while !stack_h.is_empty() || !stack_v.is_empty() {
            while let Some(hi) = stack_h.pop() {
                comp_h_idx.push(hi);
                let hs = h_segs[hi];
                for (vi, vs) in v_segs.iter().enumerate() {
                    if !v_used[vi]
                        && vs.x + cross_tol >= hs.x0
                        && vs.x <= hs.x1 + cross_tol
                        && hs.y + cross_tol >= vs.y0
                        && hs.y <= vs.y1 + cross_tol
                    {
                        v_used[vi] = true;
                        stack_v.push(vi);
                    }
                }
            }
            while let Some(vi) = stack_v.pop() {
                comp_v_idx.push(vi);
                let vs = v_segs[vi];
                for (hi, hs) in h_segs.iter().enumerate() {
                    if !h_used[hi]
                        && vs.x + cross_tol >= hs.x0
                        && vs.x <= hs.x1 + cross_tol
                        && hs.y + cross_tol >= vs.y0
                        && hs.y <= vs.y1 + cross_tol
                    {
                        h_used[hi] = true;
                        stack_h.push(hi);
                    }
                }
            }
        }

        if comp_v_idx.is_empty() {
            // 수직선과 전혀 만나지 않은 수평선은 2단계(3선 통계표)에서 처리하도록 복구
            for &hi in &comp_h_idx {
                h_used[hi] = false;
            }
            continue;
        }

        let mut comp_h: Vec<HSegQ4> = comp_h_idx.iter().map(|&i| h_segs[i]).collect();
        let comp_v: Vec<VSegQ4> = comp_v_idx.iter().map(|&i| v_segs[i]).collect();

        // 좌우 외곽 세로선이 생략되어 하단 마감선이 헤더 세로선과 분리된 반개방형 표의 동일 폭 수평선 흡수
        let min_x = comp_h.iter().map(|s| s.x0).min().unwrap_or(0);
        let max_x = comp_h.iter().map(|s| s.x1).max().unwrap_or(0);
        let cur_max_y = comp_h.iter().map(|s| s.y).max().unwrap_or(0);
        let span_tol = PDFV_Q4_ONE_PT * 16;
        for (hi2, hs2) in h_segs.iter().enumerate() {
            if h_used[hi2] || hs2.y <= cur_max_y {
                continue;
            }
            if (hs2.x0 - min_x).abs() <= span_tol && (hs2.x1 - max_x).abs() <= span_tol {
                let touches_other_v = v_segs.iter().enumerate().any(|(vi, vs)| {
                    !comp_v_idx.contains(&vi)
                        && vs.x + cross_tol >= hs2.x0
                        && vs.x <= hs2.x1 + cross_tol
                        && hs2.y + cross_tol >= vs.y0
                        && hs2.y <= vs.y1 + cross_tol
                });
                if !touches_other_v {
                    h_used[hi2] = true;
                    comp_h.push(*hs2);
                }
            }
        }

        if let Some(tbl) = build_single_table_from_cluster(
            page_w_q4,
            page_h_q4,
            &comp_h,
            &comp_v,
            &shaded_boxes,
            &glyphs,
            false,
        ) {
            tables.push(tbl);
        }
    }

    // 2단계: 세로 실선이 없는 3선 표(Three-Line 통계·학술 표) 복원
    let mut three_used = h_used;
    for i in 0..h_segs.len() {
        if three_used[i] {
            continue;
        }
        let base = h_segs[i];
        let base_w = base.x1 - base.x0;
        if base_w < PDFV_MIN_TABLE_WIDTH_Q4 {
            continue;
        }
        let x_tol = (base_w / 18).clamp(PDFV_Q4_ONE_PT * 10, PDFV_Q4_ONE_PT * 28);
        let mut group = vec![base];
        let mut g_idx = vec![i];
        for j in (i + 1)..h_segs.len() {
            if three_used[j] {
                continue;
            }
            let cand = h_segs[j];
            if (cand.x0 - base.x0).abs() <= x_tol && (cand.x1 - base.x1).abs() <= x_tol {
                group.push(cand);
                g_idx.push(j);
            }
        }
        if group.len() < 3 {
            continue;
        }
        let gy0 = group.iter().map(|s| s.y).min().unwrap_or(0);
        let gy1 = group.iter().map(|s| s.y).max().unwrap_or(0);
        let overlaps = tables.iter().any(|t| {
            !(base.x1 < t.x0_q4 || base.x0 > t.x1_q4 || gy1 < t.y0_q4 || gy0 > t.y1_q4)
        });
        if overlaps {
            continue;
        }

        if let Some(tbl) = build_single_table_from_cluster(
            page_w_q4,
            page_h_q4,
            &group,
            &[],
            &shaded_boxes,
            &glyphs,
            true,
        ) {
            for &idx in &g_idx {
                three_used[idx] = true;
            }
            tables.push(tbl);
        }
    }

    tables.sort_by_key(|t| (t.y0_q4, t.x0_q4));
    tables
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pt(v: i32) -> i32 {
        v * PDFV_Q4_ONE_PT
    }

    fn glyph(x0_pt: i32, y0_pt: i32, x1_pt: i32, y1_pt: i32, txt: &str) -> PdfGlyphQ4 {
        PdfGlyphQ4 {
            x0: pt(x0_pt),
            y0: pt(y0_pt),
            x1: pt(x1_pt),
            y1: pt(y1_pt),
            font_q4: pt(10),
            is_bold: false,
            text: txt.to_string(),
        }
    }

    #[test]
    fn test_pdf_vector_table_semi_open_merged_headers_and_softwrap() {
        // 한국 공문서 반개방형 표:
        // - 좌(x=40), 우(x=440) 외곽 세로선이 생략됨!
        // - 헤더 2단 병합: (0,0) "구 분" [단음절 자간! rowspan=2], (0,1) "2025년 실적" [colspan=2] -> 하위 (1,1) "건수", (1,2) "금액"
        // - 본문 2행:
        //   행1: 좌측 스텁이 2줄 Soft-wrap("지방자치단체" + "행정안전부"), 우측 건수 "120", 금액 "4,500" (중간 가로 실선 없음!)
        //   행2: 좌측 스텁 "교육청", 건수 "85", 금액 "2,100"
        let h_segs = vec![
            HSegQ4 { y: pt(50), x0: pt(40), x1: pt(440), stroke_w: 16 },
            HSegQ4 { y: pt(75), x0: pt(180), x1: pt(440), stroke_w: 16 }, // (0,0) 아래는 열려 있어 rowspan=2!
            HSegQ4 { y: pt(100), x0: pt(40), x1: pt(440), stroke_w: 16 },
            HSegQ4 { y: pt(190), x0: pt(40), x1: pt(440), stroke_w: 16 },
        ];
        // 내부 세로선 2개만 존재 (x=180, x=310 [y=75..190])
        let v_segs = vec![
            VSegQ4 { x: pt(180), y0: pt(50), y1: pt(190), stroke_w: 16 },
            VSegQ4 { x: pt(310), y0: pt(75), y1: pt(190), stroke_w: 16 },
        ];
        let glyphs = vec![
            // 한컴 단음절 등간격 "구" "분" -> "구분"으로 단일 결합되어야 함
            glyph(85, 68, 95, 78, "구"),
            glyph(110, 68, 120, 78, "분"),
            // 우측 그룹 헤더 (colspan=2)
            glyph(275, 58, 345, 68, "2025년 실적"),
            glyph(230, 83, 255, 93, "건수"),
            glyph(360, 83, 385, 93, "금액"),
            // 본문 행 1: 좌측 열만 2줄 줄바꿈(Soft-wrap), 우측 수치 열들은 1줄
            glyph(60, 110, 130, 120, "지방자치단체"),
            glyph(60, 126, 120, 136, "행정안전부"),
            glyph(235, 118, 258, 128, "120"),
            glyph(360, 118, 395, 128, "4,500"),
            // 본문 행 2: 무선(unruled) 다음 데이터 행 -> 다열 동시 점유로 정확히 행 분할되어야 함!
            glyph(60, 158, 100, 168, "교육청"),
            glyph(238, 158, 255, 168, "85"),
            glyph(360, 158, 395, 168, "2,100"),
        ];

        let tables = reconstruct_pdf_tables_q4(pt(595), pt(842), &h_segs, &v_segs, &[], &glyphs);
        assert_eq!(tables.len(), 1);
        let t = &tables[0];
        assert_eq!(t.cols, 3);
        assert_eq!(t.rows, 4, "헤더 2행 + 본문 2행(Soft-wrap 미분할, 무선 2번째 행 분할) = 4행이어야 함");
        assert!(t.html.contains("<th rowspan=\"2\">구분</th>"), "actual html: {}", t.html);
        assert!(t.html.contains("<th colspan=\"2\">2025년 실적</th>"), "actual html: {}", t.html);
        assert!(
            t.html.contains("<th>지방자치단체 행정안전부</th><td>120</td><td>4,500</td>"),
            "Soft-wrap 줄바꿈이 단일 셀로 보존되어야 함: {}",
            t.html
        );
        assert!(
            t.html.contains("<th>교육청</th><td>85</td><td>2,100</td>"),
            "무선 데이터 행이 정확히 분할되어야 함: {}",
            t.html
        );
    }

    #[test]
    fn test_pdf_vector_rejects_single_box_callout() {
        // 수능 <보기> 같은 1x1 사각 박스는 절대 표로 검출되면 안 됨
        let h_segs = vec![
            HSegQ4 { y: pt(100), x0: pt(50), x1: pt(450), stroke_w: 16 },
            HSegQ4 { y: pt(220), x0: pt(50), x1: pt(450), stroke_w: 16 },
        ];
        let v_segs = vec![
            VSegQ4 { x: pt(50), y0: pt(100), y1: pt(220), stroke_w: 16 },
            VSegQ4 { x: pt(450), y0: pt(100), y1: pt(220), stroke_w: 16 },
        ];
        let glyphs = vec![
            glyph(70, 120, 420, 132, "ㄱ. 가나다라마바사 아자차카타파하 문장입니다."),
            glyph(70, 150, 410, 162, "ㄴ. 두 번째 문단으로 이어지는 보기 설명입니다."),
            glyph(70, 180, 390, 192, "ㄷ. 세 번째 보기 문장입니다."),
        ];
        let tables = reconstruct_pdf_tables_q4(pt(595), pt(842), &h_segs, &v_segs, &[], &glyphs);
        assert!(tables.is_empty(), "1x1 <보기> 문단 박스는 표로 오탐되면 안 됨");
    }
}
