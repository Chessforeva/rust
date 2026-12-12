#![allow(dead_code)]
//! u64_chess  -  Rust port of "u64_chess C chess v.1.0" by Chessforeva, feb.2022
//!
//! A fast uint64 (bitboard) chess MoveGen logic with magic bitboards.
//! Setup position, generate legal moves, make & unmake move.
//! Check+ and checkmate# flags are calculated right in MoveGen.
//!
//! ---------------------------------------------------------------------------
//! Easy to include (no crates, no unsafe, no build script):
//!
//!   * as a program:      rustc -O u64_chess.rs        (runs the two samples)
//!   * as a library file: put it next to your main.rs and write
//!
//!         mod u64_chess;
//!         use u64_chess::*;
//!
//!         fn main() {
//!             init_u64_chess();               // optional, builds tables once
//!             let mut c = Chess::new();       // start position
//!             c.uci_move("e2e4");
//!             let mut list = MoveList::new();
//!             c.move_gen(&mut list);
//!             println!("{}", s_legal_moves(&list));
//!         }
//!
//!     (the `main` below then simply becomes an unused function of the module)
//! ---------------------------------------------------------------------------
//!
//! Differences from the C version (it had global variables):
//!   * all board state lives in the `Chess` struct, the lookup tables are
//!     built once and shared (`init_u64_chess()` / `Chess::new()` do that);
//!   * the move list is a `MoveList` (count + array of `Move`), not raw bytes;
//!   * names are snake_case: SetStartPos -> set_start_pos, MoveGen -> move_gen,
//!     uciMove -> uci_move, IsCheckNow -> is_check_now, ...
//!
//! Small fixes while porting:
//!   * a quiet move onto the en-passant square is no longer flagged as capture;
//!   * en-passant legality and en-passant / castling "check+" flags use the correct
//!     updated occupancy (the captured pawn / moved king and rook).

use std::sync::OnceLock;

pub type U64 = u64;

// ---------------------------------------------------------------------------
//  Piece indexes in Chess::p[]  (white 0..5, black 8..13)
// ---------------------------------------------------------------------------
pub const WQ: usize = 0;
pub const WR: usize = 1;
pub const WB: usize = 2;
pub const WN: usize = 3;
pub const WP: usize = 4;
pub const WK: usize = 5;
pub const BQ: usize = 8;
pub const BR: usize = 9;
pub const BB: usize = 10;
pub const BN: usize = 11;
pub const BP: usize = 12;
pub const BK: usize = 13;

pub const PIECE_CHARS: [char; 16] = [
    'Q', 'R', 'B', 'N', 'P', 'K', ' ', ' ',
    'q', 'r', 'b', 'n', 'p', 'k', ' ', ' ',
];

// ---------------------------------------------------------------------------
//  Move structure
//
//  ptype: first 4 bits is moving piece by type, next 4 bits is captured piece
//
//  flags bits:
//   bit 0 - capture
//   bit 1 - promotion
//   bit 2-3 - 00 -queen, 01 -rook, 10 -bishop, 11 -knight
//   bit 4 - en-passant capture
//   bit 5 - castling move
//   bit 6 - check+       ( if MG_CHECK_FLAG on )
//   bit 7 - checkmate#   ( if MG_CKMATE_FLAG on, after check+ detected )
// ---------------------------------------------------------------------------
pub const MF_CAPTURE: u8 = 1;
pub const MF_PROMO: u8 = 2;
pub const MF_EP: u8 = 16;
pub const MF_CASTLE: u8 = 32;
pub const MF_CHECK: u8 = 64;
pub const MF_MATE: u8 = 128;

/// Can increase performance, if legal moves only needed,
/// by disabling check+ / checkmate# status flag calculations.
pub const MG_CHECK_FLAG: bool = true;
pub const MG_CKMATE_FLAG: bool = true;

pub const MAX_MOVES: usize = 256;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Move {
    pub ptype: u8,
    pub from: u8,
    pub to: u8,
    pub flags: u8,
}

impl Move {
    /// moving piece index (0..5 white, 8..13 black)
    pub fn piece(&self) -> usize { (self.ptype & 15) as usize }
    /// captured piece index, only valid if flags & MF_CAPTURE
    pub fn captured(&self) -> usize { (self.ptype >> 4) as usize }
    pub fn is_check(&self) -> bool { self.flags & MF_CHECK != 0 }
    pub fn is_mate(&self) -> bool { self.flags & MF_MATE != 0 }
    /// "e2e4", "b7a8q", "e1g1"
    pub fn to_uci(&self) -> String {
        let mut s = String::new();
        s.push((b'a' + (self.from & 7)) as char);
        s.push((b'1' + (self.from >> 3)) as char);
        s.push((b'a' + (self.to & 7)) as char);
        s.push((b'1' + (self.to >> 3)) as char);
        if self.flags & MF_PROMO != 0 {
            s.push(PIECE_CHARS[8 + ((self.flags >> 2) & 3) as usize]);
        }
        s
    }
}

#[derive(Clone)]
pub struct MoveList {
    pub count: usize,
    pub moves: [Move; MAX_MOVES],
}

impl MoveList {
    pub fn new() -> Self {
        MoveList { count: 0, moves: [Move::default(); MAX_MOVES] }
    }
    #[inline]
    pub fn push(&mut self, m: Move) {
        if self.count < MAX_MOVES {
            self.moves[self.count] = m;
            self.count += 1;
        }
    }
    pub fn as_slice(&self) -> &[Move] { &self.moves[..self.count] }
    pub fn iter(&self) -> std::slice::Iter<'_, Move> { self.as_slice().iter() }
}

impl Default for MoveList {
    fn default() -> Self { Self::new() }
}

// ---------------------------------------------------------------------------
//  Constants
// ---------------------------------------------------------------------------

// castling constants (bits of kings and rooks on their start squares)
const CASTLE_E1H1: u64 = 144;
const CASTLE_E1C1: u64 = 17;
const CASTLE_E8H8: u64 = 9u64 << 60;
const CASTLE_E8C8: u64 = 17u64 << 56;
const NOT_CASTLE_WHITE: u64 = !145u64;
const NOT_CASTLE_BLACK: u64 = !(145u64 << 56);
const CASTLE_ALL: u64 = (145u64 << 56) | 145u64;

const SQ_F1G1: u64 = 96;
const SQ_D1C1B1: u64 = 14;
const SQ_F8G8: u64 = 6u64 << 60;
const SQ_D8C8B8: u64 = 14u64 << 56;

const B2G7: u64 = 0x007E7E7E7E7E7E00;

// pre-generated constants, magicgen bc16
const BISHOP_MAGICS: [u64; 64] = [
    0x6CFFD8B9D37E06BB, 0x7C178C7BF7F57CAE, 0xBD98AC81272FB5B8, 0xEDFAE51870C9F19F, 0x87F47FB1C074593A, 0xD7C16D85CA270CF5, 0x5BA782D5B7C17BB3, 0x3A4C9A5ACF80510D,
    0x6D57FAB6246EF2B3, 0x0BD74D62FC617A7B, 0x9584DA4D20B959BD, 0x6F723DEBECA069F4, 0xF4ACC795CB2D5CB5, 0x43C4F193D04AD6A9, 0x612085F344704B15, 0xE1A9E4CF7060D21F,
    0x596BEA7F05C0FE36, 0x6214025A7E63AD2F, 0x15912315DA5016A0, 0xBB3A96FA5092215F, 0x51C771E8BDF392C0, 0x7AEB8FC497D0BC32, 0x36FB5CF010EC579E, 0x34EB7C64AE28C243,
    0x4212BD8C83A6E4C0, 0xE0412592D1C1C3FF, 0x7751B104DA2A81FB, 0xF730B59B8571381C, 0x634900EA035C3400, 0xC840D3F3B6F9B929, 0x39C239F3FC93CB76, 0x66C5D96788357B03,
    0xD9824BEFC9415C11, 0xCD7DF0EFE183E6E3, 0xD79C76F086E33E64, 0x4DBA5F8501CE2400, 0xCBAF744A8043F100, 0x617DBA463E646CFF, 0x61B7B064856AD941, 0x5E682D8D0B916E5D,
    0xFD9CACF9DA01803E, 0xF6779696FF3E7EE0, 0x6FE2E5338E0C1248, 0x72165A308C570B6E, 0xAF7756B732E846E2, 0x6B1A5D734E172568, 0x2197A3345514B9D9, 0x678DBC7501FB2C50,
    0x78612467DABD1F04, 0x33966792F76720D1, 0x96C66374DDFB3360, 0x53860F0EE0C8CD45, 0x534290A02B766B2C, 0x5595C747518329FB, 0x4370788E0145B955, 0xFD35BBAF299013D9,
    0x6E266965ADAF646C, 0xA1DEEFF0A585674F, 0xD262607972DD3A36, 0xD46BC2B72BF218A5, 0x562CDC3F02EC43F5, 0x2AA80F72248BE656, 0x91F23AC46A1EE715, 0x013FB443B15EB41A,
];

const ROOK_MAGICS: [u64; 64] = [
    0xFF260527D2CAC700, 0x4CF0F24E7D5A5800, 0x829576FC130A3080, 0x5CFB475FC91E1100, 0x1C6E08D3004F2600, 0xF1B1998208AC1078, 0x06FCBDB2CB1BC4A8, 0x938C7FC1E07D6298,
    0x4E2D37B8F9E42E39, 0x45719CD9ACBBEB00, 0x29FBB48EFBF98AC0, 0xBBE3DBB8542C8C80, 0x1B0CBBC889E0A010, 0x784844442DBFABB8, 0x08320F627EE206D0, 0xE651EECBDD946AE0,
    0xBD8AEA197A509A03, 0x6412AE5F67893D00, 0x4CD4742FDEAA6A00, 0x324FDAC71DBAE100, 0x0D6F612384FF4DB0, 0xC0322570866933F0, 0xFE527633BA19DCCC, 0x65DD6D0E8C0A245C,
    0xCCD36B245D1A34BF, 0x301B25F9D1808F00, 0xCDD5B0E696401E00, 0xAA567462A1BFE7C0, 0xCB8D9FFE2B0A4540, 0xB002D050508A8808, 0x90DBCB9AA74E5DEC, 0x52BD607AD16823CE,
    0x6789D8D2F2B06E12, 0x84DBDAD1C0C9E180, 0xECA9A368B64154C0, 0xCB663F3098641DE0, 0x900DB76EA2B3CE30, 0x09A70669D4010E20, 0xC512D6EE770DE5A0, 0x797423BE8627BC94,
    0x8A3D575077F24F63, 0x0EC9B8F218AB9D00, 0x0C8587D6C0DD33C0, 0x60AF95CADD982560, 0xACC5169EB71CA590, 0x160D1C32B7BC6398, 0x88B6F3A8886C2D2A, 0x4C5BC7A588A0AB5C,
    0x0A2F0CEF3B7D0C39, 0xEF4D5C4858599E00, 0x1B041BF13B674200, 0xFB6B678E03BAAE00, 0xC277382FB0280FE0, 0x5C8971741F006128, 0x8A909A7AC999AAAC, 0x5405CD9DAE7D3E08,
    0x9D4D6B7CC2DAD786, 0xCE3D0AD07A35766A, 0xC0EA25A977591592, 0xC5C9BB5E7D8EF022, 0xB1552E04EC9C49E9, 0x9C16B80885B53F9E, 0xDE285EF1DAC7D27A, 0x441830E566CDF37A,
];

// pre-generated constants, pawnMagicGen created (BitCount=4, >>60)
const PAWN_MAGICS_WHITE: [u64; 64] = [
    0x6CFFD8BCD3813025, 0xD124186042012412, 0x47D1CB98DC98C626, 0x9960A3319A0370A7, 0xF57AA11C65FA8AEC, 0x666F4312B4C037E1, 0x2A68DDD475354CE9, 0xA2E0E09B5C0EE01D,
    0xE2791197D71749EF, 0x8041E0F89AAFD8F1, 0xC4E86860077C1E6B, 0xF21CA852246F6593, 0x2494C41F7D900347, 0x6674B60D9A900A65, 0xBF709C4103B32D43, 0x7E7C73602722894B,
    0x753A0BE05B7409DE, 0xFAD801465CEBC598, 0x75491B383EB986CE, 0x160836D6E157ADEF, 0x4293770388AFED51, 0xFC00457C53A7A8CC, 0x933A416F7FA1BEFB, 0x3A6DD28A944A89A4,
    0x2B32C9EDE5D36625, 0x598807C071807290, 0x51F67A2B4FCD94BE, 0x30468DEB19182555, 0x52502DB0AE2A8854, 0xC766DFDBFA0EE2B9, 0x138F57656ADC76B5, 0x096D4FAF27875385,
    0xF6C08BB990BB080D, 0xEA57DFA529A2C4FE, 0x5159A8BE8414092B, 0x2F7650DCB9C84A47, 0xCB9D650D37ED81BD, 0xC98D4D7C35F95288, 0x9AFC4746431B8281, 0xAC7E6366E9AEC902,
    0xE50204A876F2910C, 0xDCDA62861C5E9DF2, 0xB3E7DCF35BC01861, 0xDF5BC8E4CB5AC47D, 0x985E5D3573EE5DA0, 0x3F622C3D95F8D13F, 0x9CE96D4D9B47C5E4, 0x47C859E4A93F3B86,
    0x8B9EE7CFD60C44A9, 0x48CD5724C7FD3EF1, 0xEBE321BE5396A4C7, 0x781EF3D4A0CBADCF, 0x74B6985859DD0E89, 0xAB099F864255121A, 0x4B32732AFF896361, 0x3C4755EB59E83C65,
    0x0D08957E08521372, 0xFDF19B39AD6BC6B2, 0xF4D721133D240DA9, 0x8C3481A7C4E3D2BF, 0x06CFF88D337EFF50, 0x1D7AC438742547AC, 0xCDDBF6FB9AA9832D, 0x6B9E69C6883FA50B,
];

const PAWN_MAGICS_BLACK: [u64; 64] = [
    0x3BE7FC46927CF82F, 0x4AAC763FA470CE98, 0x0FF62BEE8FBD5F76, 0xB2589E054CC0E43C, 0x0D88BB0FD4C3F231, 0x20F213C013DD9FEA, 0xD0B2B77848F0A66D, 0xEB14C34F54F2D57A,
    0x19D7C8BAC44A9A6F, 0x9E090BB094DEE86D, 0xBA473B4EB44158E8, 0xA844702091EB8067, 0x23EC2A26EF0BE169, 0x4EF88CEE76CE3FC9, 0x0F17C5CCB32A834D, 0xC4D1814E4C75D21B,
    0x03976178DFD226F3, 0xB117C3E4260AEE44, 0xD9A5F62FFCC2D7EE, 0x4391D38271B166B8, 0xE843C4FF9888ABA1, 0x121B595647031BBD, 0x2D28D420366E2A36, 0xC932750F8F70B654,
    0x021A35782B70B577, 0x22484DC1D25713C4, 0x0E921CE58FA7D771, 0xA4454E470A24AC31, 0xA1A0D233233A1672, 0xECBB9B320FD66DD3, 0xFF52D3BAFC80874B, 0x016A9AD5C6274070,
    0x6761EA34FECAFF77, 0xCB99473867611CA4, 0x93E2A89D1DAF3327, 0xB0C4D93293A295C1, 0xC80CF6EC257F7312, 0x5AFA753D0ACD0130, 0x96AF80A64DEF717D, 0xF8ACCB6A2FE5196F,
    0xDD0A4D5B5C1D215E, 0xC34300BB46EB9347, 0x5411B3BE16DA5F92, 0x684585F768A7CE1B, 0x941465C6672E1F57, 0x2D7C51046B0EAA08, 0x648D13FAED26DA3E, 0xA4EC588D84466058,
    0x49130F7B82174554, 0xAAA5518D3961B481, 0xB27780EAA746F79F, 0xD1D092A030E42126, 0x7C0C9FF0C8720D80, 0x38B93FAD85A2150D, 0x1E7F6AF95FC31136, 0x1CFB3E0C75045016,
    0x05A7788C6DC71739, 0x0C32324921486AA6, 0xFDB67D5B6271DEF2, 0x76711792B83C3F48, 0xA57A37C961F4B050, 0x24AB64AD89927642, 0x8140B8DA4374A11F, 0x01D5067165EACDA4,
];

// ---------------------------------------------------------------------------
//  Lookup tables (built once, shared by all Chess instances)
// ---------------------------------------------------------------------------
pub struct Tables {
    bishop_mask: [u64; 64],
    rook_mask: [u64; 64],
    bishop_legals: Vec<u64>, // [sq<<16 | magic index]
    rook_legals: Vec<u64>,
    knight: [u64; 64],
    king: [u64; 64],
    pawn_mask_w: [u64; 64],
    pawn_mask_b: [u64; 64],
    pawn_w_legals: Vec<u64>, // [sq<<4 | magic index]
    pawn_b_legals: Vec<u64>,
    pawn_w_atck: [u64; 64], // squares from where white pawns attack the square
    pawn_b_atck: [u64; 64],
}

/// Squares reached by sliding from `sq`. blocked=false: full rays (mask),
/// blocked=true: rays stop at (and include) the first piece in `occ`.
fn rays(sq: usize, bishop: bool, occ: u64, blocked: bool) -> u64 {
    const BD: [(i32, i32); 4] = [(-1, -1), (1, -1), (-1, 1), (1, 1)];
    const RD: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, 1), (0, -1)];
    let dirs = if bishop { &BD } else { &RD };
    let mut r = 0u64;
    for &(dv, dh) in dirs.iter() {
        let mut v = (sq >> 3) as i32 + dv;
        let mut h = (sq & 7) as i32 + dh;
        while v >= 0 && v < 8 && h >= 0 && h < 8 {
            let b = 1u64 << (v * 8 + h);
            r |= b;
            if blocked && (occ & b) != 0 {
                break;
            }
            v += dv;
            h += dh;
        }
    }
    r
}

/// One-step jumps (knight / king)
fn leaps(sq: usize, deltas: &[(i32, i32)]) -> u64 {
    let mut r = 0u64;
    for &(dv, dh) in deltas {
        let v = (sq >> 3) as i32 + dv;
        let h = (sq & 7) as i32 + dh;
        if v >= 0 && v < 8 && h >= 0 && h < 8 {
            r |= 1u64 << (v * 8 + h);
        }
    }
    r
}

/// All squares that matter for pawn moves (push, double push, captures)
fn pawn_mask(sq: usize, black: bool) -> u64 {
    let v = (sq >> 3) as i32;
    let h = (sq & 7) as i32;
    if !(v > 0 && v < 7) {
        return 0;
    }
    let nv = if black { v - 1 } else { v + 1 };
    let s = (nv * 8 + h) as usize;
    let mut b = 1u64 << s;
    if h > 0 { b |= 1u64 << (s - 1); }
    if h < 7 { b |= 1u64 << (s + 1); }
    if black {
        if nv == 5 { b |= 1u64 << (s - 8); }
    } else if nv == 2 {
        b |= 1u64 << (s + 8);
    }
    b
}

/// Pseudo-legal pawn moves for the given occupancy (captures only on occupied)
fn pawn_moves(sq: usize, black: bool, occ: u64) -> u64 {
    let v = (sq >> 3) as i32;
    let h = (sq & 7) as i32;
    if !(v > 0 && v < 7) {
        return 0;
    }
    let nv = if black { v - 1 } else { v + 1 };
    let s = (nv * 8 + h) as usize;
    let busy = |x: usize| (occ >> x) & 1 != 0;
    let mut r = 0u64;
    let f = busy(s);
    if !f { r |= 1u64 << s; }
    if h > 0 && busy(s - 1) { r |= 1u64 << (s - 1); }
    if h < 7 && busy(s + 1) { r |= 1u64 << (s + 1); }
    if !f {
        if black {
            if nv == 5 && !busy(s - 8) { r |= 1u64 << (s - 8); }
        } else if nv == 2 && !busy(s + 8) {
            r |= 1u64 << (s + 8);
        }
    }
    r
}

fn pawn_atck(sq: usize, black: bool) -> u64 {
    let v = (sq >> 3) as i32;
    let h = (sq & 7) as i32;
    let nv = if black { v + 1 } else { v - 1 };
    if !(nv > 0 && nv < 7) {
        return 0;
    }
    let s = (nv * 8 + h) as usize;
    let mut b = 0u64;
    if h > 0 { b |= 1u64 << (s - 1); }
    if h < 7 { b |= 1u64 << (s + 1); }
    b
}

impl Tables {
    fn build() -> Tables {
        let mut t = Tables {
            bishop_mask: [0; 64],
            rook_mask: [0; 64],
            bishop_legals: vec![0u64; 64 << 16],
            rook_legals: vec![0u64; 64 << 16],
            knight: [0; 64],
            king: [0; 64],
            pawn_mask_w: [0; 64],
            pawn_mask_b: [0; 64],
            pawn_w_legals: vec![0u64; 64 << 4],
            pawn_b_legals: vec![0u64; 64 << 4],
            pawn_w_atck: [0; 64],
            pawn_b_atck: [0; 64],
        };

        const KN: [(i32, i32); 8] = [(-1, -2), (1, -2), (-2, 1), (2, -1), (-1, 2), (1, 2), (-2, -1), (2, 1)];
        const KG: [(i32, i32); 8] = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1)];

        for sq in 0..64usize {
            // --- bishops and rooks
            for &bishop in [true, false].iter() {
                let mut mask = rays(sq, bishop, 0, false);
                if ((1u64 << sq) & B2G7) != 0 {
                    mask &= B2G7;
                }
                let (magic, table) = if bishop {
                    t.bishop_mask[sq] = mask;
                    (BISHOP_MAGICS[sq], &mut t.bishop_legals)
                } else {
                    t.rook_mask[sq] = mask;
                    (ROOK_MAGICS[sq], &mut t.rook_legals)
                };
                let mut bits = [0usize; 16];
                let mut n = 0usize;
                for s in 0..64usize {
                    if (mask >> s) & 1 != 0 {
                        bits[n] = s;
                        n += 1;
                    }
                }
                for i in 0u32..(1u32 << n) {
                    let mut occ = 0u64;
                    for j in 0..n {
                        if (i >> j) & 1 != 0 {
                            occ |= 1u64 << bits[j];
                        }
                    }
                    let idx = (occ.wrapping_mul(magic) >> 48) as usize;
                    table[(sq << 16) | idx] = rays(sq, bishop, occ, true);
                }
            }

            // --- pawns
            for &black in [false, true].iter() {
                let mask = pawn_mask(sq, black);
                let (magic, table) = if black {
                    t.pawn_mask_b[sq] = mask;
                    t.pawn_b_atck[sq] = pawn_atck(sq, true);
                    (PAWN_MAGICS_BLACK[sq], &mut t.pawn_b_legals)
                } else {
                    t.pawn_mask_w[sq] = mask;
                    t.pawn_w_atck[sq] = pawn_atck(sq, false);
                    (PAWN_MAGICS_WHITE[sq], &mut t.pawn_w_legals)
                };
                let mut bits = [0usize; 8];
                let mut n = 0usize;
                for s in 0..64usize {
                    if (mask >> s) & 1 != 0 {
                        bits[n] = s;
                        n += 1;
                    }
                }
                for i in 0u32..(1u32 << n) {
                    let mut occ = 0u64;
                    for j in 0..n {
                        if (i >> j) & 1 != 0 {
                            occ |= 1u64 << bits[j];
                        }
                    }
                    let idx = (occ.wrapping_mul(magic) >> 60) as usize;
                    table[(sq << 4) | idx] = pawn_moves(sq, black, occ);
                }
            }

            t.knight[sq] = leaps(sq, &KN);
            t.king[sq] = leaps(sq, &KG);
        }
        t
    }

    // rays of moves combined with occupancy mask
    #[inline]
    pub fn bishop_move(&self, sq: usize, occ: u64) -> u64 {
        let i = ((occ & self.bishop_mask[sq]).wrapping_mul(BISHOP_MAGICS[sq]) >> 48) as usize;
        self.bishop_legals[(sq << 16) | i]
    }
    #[inline]
    pub fn rook_move(&self, sq: usize, occ: u64) -> u64 {
        let i = ((occ & self.rook_mask[sq]).wrapping_mul(ROOK_MAGICS[sq]) >> 48) as usize;
        self.rook_legals[(sq << 16) | i]
    }
    #[inline]
    pub fn white_pawn_move(&self, sq: usize, occ: u64) -> u64 {
        let i = ((occ & self.pawn_mask_w[sq]).wrapping_mul(PAWN_MAGICS_WHITE[sq]) >> 60) as usize;
        self.pawn_w_legals[(sq << 4) | i]
    }
    #[inline]
    pub fn black_pawn_move(&self, sq: usize, occ: u64) -> u64 {
        let i = ((occ & self.pawn_mask_b[sq]).wrapping_mul(PAWN_MAGICS_BLACK[sq]) >> 60) as usize;
        self.pawn_b_legals[(sq << 4) | i]
    }
}

static TABLES: OnceLock<Tables> = OnceLock::new();

/// The shared lookup tables, built on first use.
pub fn tables() -> &'static Tables {
    TABLES.get_or_init(Tables::build)
}

/// Init, may be called once on start (it is safe to skip or repeat it,
/// `Chess::new()` makes sure the tables exist).
pub fn init_u64_chess() {
    tables();
}

// ---------------------------------------------------------------------------
//  The chess board
// ---------------------------------------------------------------------------
#[derive(Clone)]
pub struct Chess {
    t: &'static Tables,
    /// piece bitboards, index WQ..WK, BQ..BK (see constants above)
    pub p: [u64; 16],
    /// EnPassant square
    pub enpsq: u64,
    /// Castling bits of kings, rooks
    pub castles: u64,
    /// 0-white / 1-black to move
    pub to_move: u8,
    undo: Vec<[u64; 14]>,
    one_move: bool, // internal to verify checkmates (exit on first legal move)
}

impl Default for Chess {
    fn default() -> Self { Self::new() }
}

impl Chess {
    /// New board in the beginning position.
    pub fn new() -> Chess {
        let mut c = Chess {
            t: tables(),
            p: [0; 16],
            enpsq: 0,
            castles: 0,
            to_move: 0,
            undo: Vec::with_capacity(1024),
            one_move: false,
        };
        c.set_start_pos();
        c
    }

    /// Clear and set chess beginning position
    pub fn set_start_pos(&mut self) {
        self.p = [0; 16];
        self.p[WK] = 16;
        self.p[WQ] = 8;
        self.p[WR] = 129;
        self.p[WB] = 36;
        self.p[WN] = 66;
        self.p[WP] = 65280;
        self.p[BK] = 1u64 << 60;
        self.p[BQ] = 1u64 << 59;
        self.p[BR] = (1u64 << 56) | (1u64 << 63);
        self.p[BB] = (1u64 << 58) | (1u64 << 61);
        self.p[BN] = (1u64 << 57) | (1u64 << 62);
        self.p[BP] = 255u64 << 48;
        self.enpsq = 0;
        self.castles = CASTLE_ALL;
        self.to_move = 0;
        self.undo.clear();
    }

    /// Put a piece directly on board "Pe2", "ng8"; clear a square with " a3"
    pub fn put_piece(&mut self, piece_at: &str) {
        let b = piece_at.as_bytes();
        if b.len() < 3 {
            return;
        }
        let pc = b[0] as char;
        let sq = ((b[2].wrapping_sub(b'1') & 7) << 3) | (b[1].wrapping_sub(b'a') & 7);
        let bit = 1u64 << sq;
        for i in 0..14usize {
            if i == 6 || i == 7 {
                continue;
            }
            if pc == ' ' {
                self.p[i] &= !bit;
            } else if PIECE_CHARS[i] == pc {
                self.p[i] |= bit;
            }
        }
    }

    /// UCI interface, set FEN position (the move counters are ignored).
    /// Missing fields are fine: "7R/1B1N4/8/3r4/1K2k3/8/5Q2/8 w"
    pub fn set_by_fen(&mut self, fen: &str) {
        self.p = [0; 16];
        let mut it = fen.split_whitespace();

        let (mut x, mut y) = (0i32, 7i32);
        for c in it.next().unwrap_or("").chars() {
            match c {
                '/' => { x = 0; y -= 1; }
                '1'..='8' => { x += c as i32 - '0' as i32; }
                _ => {
                    if let Some(j) = PIECE_CHARS.iter().position(|&pc| pc == c && pc != ' ') {
                        if x < 8 && y >= 0 {
                            self.p[j] |= 1u64 << (y * 8 + x);
                        }
                    }
                    x += 1;
                }
            }
        }

        self.to_move = if it.next() == Some("b") { 1 } else { 0 };

        self.castles = 0;
        for c in it.next().unwrap_or("-").chars() {
            match c {
                'K' => self.castles |= CASTLE_E1H1,
                'Q' => self.castles |= CASTLE_E1C1,
                'k' => self.castles |= CASTLE_E8H8,
                'q' => self.castles |= CASTLE_E8C8,
                _ => {}
            }
        }

        self.enpsq = 0;
        if let Some(e) = it.next() {
            let b = e.as_bytes();
            if b.len() >= 2 && b[0] >= b'a' && b[0] <= b'h' && b[1] >= b'1' && b[1] <= b'8' {
                self.enpsq = 1u64 << (((b[1] - b'1') << 3) | (b[0] - b'a'));
            }
        }
        self.undo.clear();
    }

    /// Get current FEN of the position
    pub fn get_fen(&self) -> String {
        let mut s = String::new();
        for y in (0..8usize).rev() {
            let mut empty = 0;
            for x in 0..8usize {
                let bit = 1u64 << ((y << 3) + x);
                let mut c = ' ';
                for j in 0..14usize {
                    if j == 6 || j == 7 { continue; }
                    if self.p[j] & bit != 0 { c = PIECE_CHARS[j]; }
                }
                if c == ' ' {
                    empty += 1;
                } else {
                    if empty > 0 { s.push((b'0' + empty) as char); empty = 0; }
                    s.push(c);
                }
            }
            if empty > 0 { s.push((b'0' + empty) as char); }
            if y > 0 { s.push('/'); }
        }
        s.push(' ');
        s.push(if self.to_move != 0 { 'b' } else { 'w' });
        s.push(' ');
        let mut cs = String::new();
        if (self.castles & CASTLE_E1H1) == CASTLE_E1H1 { cs.push('K'); }
        if (self.castles & CASTLE_E1C1) == CASTLE_E1C1 { cs.push('Q'); }
        if (self.castles & CASTLE_E8H8) == CASTLE_E8H8 { cs.push('k'); }
        if (self.castles & CASTLE_E8C8) == CASTLE_E8C8 { cs.push('q'); }
        if cs.is_empty() { cs.push('-'); }
        s.push_str(&cs);
        s.push(' ');
        if self.enpsq == 0 {
            s.push('-');
        } else {
            let sq = self.enpsq.trailing_zeros() as u8;
            s.push((b'a' + (sq & 7)) as char);
            s.push((b'1' + (sq >> 3)) as char);
        }
        s.push_str(" 0 1");
        s
    }

    // -----------------------------------------------------------------------
    //  helpers
    // -----------------------------------------------------------------------
    #[inline]
    fn occ_of(&self, base: usize) -> u64 {
        self.p[base] | self.p[base + 1] | self.p[base + 2]
            | self.p[base + 3] | self.p[base + 4] | self.p[base + 5]
    }

    /// piece sets of one side, in the order Q,R,B,N,P,K
    #[inline]
    fn sets(&self, black: bool) -> [u64; 6] {
        let b = if black { 8 } else { 0 };
        [self.p[b], self.p[b + 1], self.p[b + 2], self.p[b + 3], self.p[b + 4], self.p[b + 5]]
    }

    /// Is square `sq` attacked by pieces `a` (Q,R,B,N,P,K) of the given colour?
    #[inline]
    fn attacked(&self, sq: usize, by_black: bool, occ: u64, a: &[u64; 6]) -> bool {
        let t = self.t;
        let pawn_att = if by_black { t.pawn_b_atck[sq] } else { t.pawn_w_atck[sq] };
        (t.king[sq] & a[5]) != 0
            || (t.knight[sq] & a[3]) != 0
            || (t.rook_move(sq, occ) & (a[1] | a[0])) != 0
            || (t.bishop_move(sq, occ) & (a[2] | a[0])) != 0
            || (pawn_att & a[4]) != 0
    }

    #[inline]
    fn sq_attacked(&self, sq: usize, by_black: bool, occ: u64) -> bool {
        let a = self.sets(by_black);
        self.attacked(sq, by_black, occ, &a)
    }

    /// Would the enemy king be attacked by our pieces `own` on board `occ`?
    #[inline]
    fn gives_check(&self, black: bool, own: &[u64; 6], occ: u64) -> bool {
        let ek = self.p[if black { 5 } else { 13 }];
        if ek == 0 {
            return false;
        }
        self.attacked(ek.trailing_zeros() as usize, black, occ, own)
    }

    /// Returns: true = check+ (side to move is in check)
    pub fn is_check_now(&self) -> bool {
        let black = self.to_move != 0;
        let k = self.p[if black { BK } else { WK }];
        if k == 0 {
            return false;
        }
        let occ = self.occ_of(0) | self.occ_of(8);
        self.sq_attacked(k.trailing_zeros() as usize, !black, occ)
    }

    /// Returns: true = checkmate# (side to move)
    pub fn is_checkmate_now(&mut self) -> bool {
        if !self.is_check_now() {
            return false;
        }
        let mut l = MoveList::new();
        self.one_move = true;
        self.move_gen(&mut l);
        self.one_move = false;
        l.count == 0
    }

    // -----------------------------------------------------------------------
    //  Make / unmake
    // -----------------------------------------------------------------------

    /// Make a chess move on board (a move from the list made by move_gen)
    pub fn do_move(&mut self, mv: &Move) {
        {
            let p = &self.p;
            self.undo.push([
                p[WQ], p[WR], p[WB], p[WN], p[WP], p[WK],
                p[BQ], p[BR], p[BB], p[BN], p[BP], p[BK],
                self.castles, self.enpsq,
            ]);
        }
        let black = self.to_move != 0;
        let ty = (mv.ptype & 15) as usize;
        let fr = 1u64 << mv.from;
        let to = 1u64 << mv.to;
        let fl = mv.flags;

        if fl & MF_CAPTURE != 0 {
            self.p[(mv.ptype >> 4) as usize] &= !to;
        }
        self.p[ty] &= !fr; // move from
        if fl & MF_PROMO != 0 {
            self.p[(if black { 8 } else { 0 }) + ((fl >> 2) & 3) as usize] |= to;
        } else {
            self.p[ty] |= to; // move to
        }
        if fl & MF_EP != 0 {
            if black { self.p[WP] &= !(to << 8); } else { self.p[BP] &= !(to >> 8); }
        }
        if self.castles != 0 {
            self.castles &= !(fr | to);
        }
        if fl & MF_CASTLE != 0 {
            let kingside = mv.to > mv.from;
            if black {
                if kingside {
                    self.p[BK] = 1u64 << 62;
                    self.p[BR] = (self.p[BR] & !(1u64 << 63)) | (1u64 << 61);
                } else {
                    self.p[BK] = 1u64 << 58;
                    self.p[BR] = (self.p[BR] & !(1u64 << 56)) | (1u64 << 59);
                }
                self.castles &= NOT_CASTLE_BLACK;
            } else {
                if kingside {
                    self.p[WK] = 64;
                    self.p[WR] = (self.p[WR] & !128u64) | 32;
                } else {
                    self.p[WK] = 4;
                    self.p[WR] = (self.p[WR] & !1u64) | 8;
                }
                self.castles &= NOT_CASTLE_WHITE;
            }
        }
        // if pawn double step, set en-passant square
        self.enpsq = 0;
        if (ty & 7) == 4 {
            if black {
                if mv.from > 47 && mv.to < 40 { self.enpsq = 1u64 << (mv.from - 8); }
            } else if mv.from < 16 && mv.to > 23 {
                self.enpsq = 1u64 << (mv.from + 8);
            }
        }
        self.to_move ^= 1;
    }

    /// UnMake the last made chess move (fast)
    pub fn undo_move(&mut self) {
        if let Some(u) = self.undo.pop() {
            self.to_move ^= 1;
            self.p[0..6].copy_from_slice(&u[0..6]);
            self.p[8..14].copy_from_slice(&u[6..12]);
            self.castles = u[12];
            self.enpsq = u[13];
        }
    }

    /// mstr is "e2e4", "b7a8q", "e1g1",...   Returns true if made, false on error.
    /// (MoveGen inside, so slow style)
    pub fn uci_move(&mut self, mstr: &str) -> bool {
        let b = mstr.as_bytes();
        if b.len() < 4 {
            return false;
        }
        let sq1 = ((b[1].wrapping_sub(b'1') & 7) << 3) | (b[0].wrapping_sub(b'a') & 7);
        let sq2 = ((b[3].wrapping_sub(b'1') & 7) << 3) | (b[2].wrapping_sub(b'a') & 7);
        let pr = if b.len() > 4 { b[4].to_ascii_lowercase() as char } else { '\0' };

        let mut l = MoveList::new();
        self.move_gen(&mut l);
        for i in 0..l.count {
            let m = l.moves[i];
            if m.from == sq1 && m.to == sq2
                && (pr == '\0'
                    || (m.flags & MF_PROMO != 0
                        && pr == PIECE_CHARS[8 + ((m.flags >> 2) & 3) as usize]))
            {
                self.do_move(&m);
                return true;
            }
        }
        false
    }

    // -----------------------------------------------------------------------
    //  Move generator
    // -----------------------------------------------------------------------

    /// Tries to move the piece `ty` from `sq` to all `mo` squares,
    /// verifies if own king is left under attack, saves in the list, if ok.
    fn add_move(&mut self, list: &mut MoveList, ty: usize, sq: usize, mut mo: u64, occ: u64, enemy_occ: u64) {
        let black = self.to_move != 0;
        let (ob, eb) = if black { (8usize, 0usize) } else { (0usize, 8usize) };
        let fr = 1u64 << sq;
        let is_pawn = ty == ob + 4;
        let own_king = self.p[ob + 5];

        while mo != 0 {
            let to_sq = mo.trailing_zeros() as usize;
            let to = 1u64 << to_sq;
            mo &= mo - 1;

            let mut fl = 0u8;
            let mut tc = 0u8;
            let mut excl = 0u64; // captured piece square (not attacking anymore)
            let mut occ2 = (occ & !fr) | to;

            if enemy_occ & to != 0 {
                fl = MF_CAPTURE;
                excl = to;
                for i in 0..6usize {
                    if self.p[eb + i] & to != 0 {
                        tc = (eb + i) as u8;
                        break;
                    }
                }
            } else if is_pawn && to == self.enpsq {
                let cap = if black { to << 8 } else { to >> 8 };
                fl = MF_CAPTURE | MF_EP;
                excl = cap;
                occ2 &= !cap;
                tc = (eb + 4) as u8;
            }

            // verify attacks to our king
            let king_bit = if ty == ob + 5 { to } else { own_king };
            if king_bit != 0 {
                let mut a = self.sets(!black);
                for x in a.iter_mut() {
                    *x &= !excl;
                }
                if self.attacked(king_bit.trailing_zeros() as usize, !black, occ2, &a) {
                    continue;
                }
            }

            let promo = is_pawn && (if black { to_sq < 8 } else { to_sq > 55 });
            let n = if promo { 4 } else { 1 };
            for k in 0..n {
                let mut f = fl;
                if promo {
                    f |= MF_PROMO | ((k as u8) << 2); // queen, rook, bishop, knight
                }
                if MG_CHECK_FLAG && !self.one_move {
                    let mut own = self.sets(black);
                    own[ty - ob] &= !fr;
                    if promo { own[k] |= to; } else { own[ty - ob] |= to; }
                    if self.gives_check(black, &own, occ2) {
                        f |= MF_CHECK;
                    }
                }
                list.push(Move { ptype: (ty as u8) | (tc << 4), from: sq as u8, to: to_sq as u8, flags: f });
            }
        }
    }

    /// Castlings case
    fn add_castle_move(&mut self, list: &mut MoveList, black: bool, ksq: usize, kingside: bool, occ: u64) {
        let (kto, rfrom, rto): (usize, usize, usize) = match (black, kingside) {
            (false, true) => (6, 7, 5),
            (false, false) => (2, 0, 3),
            (true, true) => (62, 63, 61),
            (true, false) => (58, 56, 59),
        };
        let mut f = MF_CASTLE;
        if MG_CHECK_FLAG && !self.one_move {
            let mut own = self.sets(black);
            own[5] = 1u64 << kto;
            own[1] = (own[1] & !(1u64 << rfrom)) | (1u64 << rto);
            let occ2 = (occ & !(1u64 << ksq) & !(1u64 << rfrom)) | (1u64 << kto) | (1u64 << rto);
            if self.gives_check(black, &own, occ2) {
                f |= MF_CHECK;
            }
        }
        let ty = if black { BK } else { WK };
        list.push(Move { ptype: ty as u8, from: ksq as u8, to: kto as u8, flags: f });
    }

    fn gen_castles(&mut self, list: &mut MoveList, black: bool, ksq: usize, occ: u64) {
        let (home, k_free, k_rights, q_free, q_rights) = if black {
            (60usize, SQ_F8G8, CASTLE_E8H8, SQ_D8C8B8, CASTLE_E8C8)
        } else {
            (4usize, SQ_F1G1, CASTLE_E1H1, SQ_D1C1B1, CASTLE_E1C1)
        };
        if ksq != home {
            return;
        }
        let en = !black;
        if (!occ & k_free) == k_free && (self.castles & k_rights) == k_rights
            && !self.sq_attacked(ksq, en, occ)       // is E1 under check+?
            && !self.sq_attacked(ksq + 1, en, occ)   // is F1 check+?
            && !self.sq_attacked(ksq + 2, en, occ)   // is G1 check+?
        {
            self.add_castle_move(list, black, ksq, true, occ);
        }
        if (!occ & q_free) == q_free && (self.castles & q_rights) == q_rights
            && !self.sq_attacked(ksq, en, occ)       // is E1 under check+?
            && !self.sq_attacked(ksq - 1, en, occ)   // is D1 check+?
            && !self.sq_attacked(ksq - 2, en, occ)   // is C1 check+?
        {
            self.add_castle_move(list, black, ksq, false, occ);
        }
    }

    /// Verifies checkmate cases, if check+ flag is set.
    fn get_checkmate_flags(&mut self, list: &mut MoveList) {
        if !list.iter().any(|m| m.flags & MF_CHECK != 0) {
            return;
        }
        let mut scratch = MoveList::new();
        for i in 0..list.count {
            if list.moves[i].flags & MF_CHECK != 0 {
                let mv = list.moves[i];
                self.do_move(&mv);
                self.one_move = true;
                self.move_gen(&mut scratch);
                self.one_move = false;
                if scratch.count == 0 {
                    list.moves[i].flags |= MF_MATE; // could not escape check
                }
                self.undo_move();
            }
        }
    }

    /// Generates the list of legal chess moves on current board
    pub fn move_gen(&mut self, list: &mut MoveList) {
        let t = self.t;
        list.count = 0;

        let black = self.to_move != 0;
        let (ob, eb) = if black { (8usize, 0usize) } else { (0usize, 8usize) };
        let own_occ = self.occ_of(ob);
        let enemy_occ = self.occ_of(eb);
        let occ = own_occ | enemy_occ;
        let n_own = !own_occ;
        let eocc = occ | self.enpsq;

        // King moves
        let kb = self.p[ob + 5];
        if kb != 0 {
            let ksq = kb.trailing_zeros() as usize;
            self.add_move(list, ob + 5, ksq, t.king[ksq] & n_own, occ, enemy_occ);
            if self.one_move && list.count > 0 { return; }
            if self.castles != 0 && !self.one_move {
                self.gen_castles(list, black, ksq, occ);
            }
        }

        // Rook moves
        let mut pc = self.p[ob + 1];
        while pc != 0 {
            let sq = pc.trailing_zeros() as usize;
            self.add_move(list, ob + 1, sq, t.rook_move(sq, occ) & n_own, occ, enemy_occ);
            pc &= pc - 1;
        }
        // Bishop moves
        let mut pc = self.p[ob + 2];
        while pc != 0 {
            let sq = pc.trailing_zeros() as usize;
            self.add_move(list, ob + 2, sq, t.bishop_move(sq, occ) & n_own, occ, enemy_occ);
            pc &= pc - 1;
        }
        // Queen moves
        let mut pc = self.p[ob];
        while pc != 0 {
            let sq = pc.trailing_zeros() as usize;
            self.add_move(list, ob, sq, t.rook_move(sq, occ) & n_own, occ, enemy_occ);
            self.add_move(list, ob, sq, t.bishop_move(sq, occ) & n_own, occ, enemy_occ);
            pc &= pc - 1;
        }
        if self.one_move && list.count > 0 { return; }

        // Knight moves
        let mut pc = self.p[ob + 3];
        while pc != 0 {
            let sq = pc.trailing_zeros() as usize;
            self.add_move(list, ob + 3, sq, t.knight[sq] & n_own, occ, enemy_occ);
            pc &= pc - 1;
        }
        // Pawn moves
        let mut pc = self.p[ob + 4];
        while pc != 0 {
            let sq = pc.trailing_zeros() as usize;
            let mo = if black { t.black_pawn_move(sq, eocc) } else { t.white_pawn_move(sq, eocc) };
            self.add_move(list, ob + 4, sq, mo & n_own, occ, enemy_occ);
            pc &= pc - 1;
        }

        if MG_CHECK_FLAG && MG_CKMATE_FLAG && !self.one_move {
            self.get_checkmate_flags(list);
        }
    }

    // -----------------------------------------------------------------------
    //  output to string
    // -----------------------------------------------------------------------

    /// Current board to string: 8 rows, then side to move + '#' / '+' / ' '
    pub fn s_board(&mut self) -> String {
        let mut b = ['.'; 64];
        for i in 0..14usize {
            if i == 6 || i == 7 { continue; }
            let mut pc = self.p[i];
            while pc != 0 {
                let sq = pc.trailing_zeros() as usize;
                b[sq] = if b[sq] == '.' { PIECE_CHARS[i] } else { '?' }; // wtf cases
                pc &= pc - 1;
            }
        }
        let mut s = String::new();
        for v in (0..8usize).rev() {
            for h in 0..8usize {
                s.push(b[(v << 3) | h]);
            }
            s.push('\n');
        }
        s.push(if self.to_move != 0 { 'b' } else { 'w' });
        s.push(if self.is_checkmate_now() { '#' } else if self.is_check_now() { '+' } else { ' ' });
        s.push('\n');
        s
    }
}

/// Legal moves to string, after move_gen
pub fn s_legal_moves(list: &MoveList) -> String {
    let mut s = String::new();
    for m in list.iter() {
        let ty = (m.ptype & 7) as usize;
        let (fr, to, flags) = (m.from, m.to, m.flags);
        if flags & MF_CASTLE != 0 {
            s.push_str(if fr > to { "O-O-O" } else { "O-O" }); // castlings
        } else {
            let p = PIECE_CHARS[ty];
            if p != 'P' && p != 'p' {
                s.push(p);
            }
            s.push((b'a' + (fr & 7)) as char);
            s.push((b'1' + (fr >> 3)) as char);
            s.push(if flags & MF_CAPTURE != 0 { 'x' } else { '-' });
            s.push((b'a' + (to & 7)) as char);
            s.push((b'1' + (to >> 3)) as char);
            if flags & MF_EP != 0 { s.push_str("ep"); }  // en-passant capture
            if flags & MF_PROMO != 0 {                   // promoted piece =Q,=R,=B,=N
                s.push('=');
                s.push(PIECE_CHARS[((flags >> 2) & 3) as usize]);
            }
        }
        if flags & MF_MATE != 0 {
            s.push('#'); // checkmate
        } else if flags & MF_CHECK != 0 {
            s.push('+'); // check+
        }
        s.push(' ');
    }
    s
}

// ---------------------------------------------------------------------------
//  Usage samples
// ---------------------------------------------------------------------------

//
//    Sample 1    Fast MoveGen with checkmate flag sample
//
pub fn sample1() {
    // fool's mate
    let mut c = Chess::new();
    c.uci_move("f2f3");
    c.uci_move("e7e5");
    c.uci_move("g2g4");

    println!("{}", c.s_board());
    let mut mv = MoveList::new();
    c.move_gen(&mut mv);
    println!("{}\n", s_legal_moves(&mv));
    println!("{}\n", c.get_fen());
}

//
//    Sample 2    The Puzzle.
//
fn samp2_seek_2w(c: &mut Chess) -> bool {
    let mut mlist = MoveList::new();
    c.move_gen(&mut mlist);
    // if checkmate flag,
    mlist.iter().any(|m| m.flags & MF_MATE != 0)
}

fn samp2_seek_1b(c: &mut Chess) -> bool {
    let mut mlist = MoveList::new();
    c.move_gen(&mut mlist);
    if mlist.count == 0 {
        return false; // stalemate?
    }
    for i in 0..mlist.count {
        let m = mlist.moves[i];
        c.do_move(&m);
        // can I avoid checkmate?
        let can = !samp2_seek_2w(c);
        c.undo_move();
        if can {
            return false; // no checkmate here
        }
    }
    true // checkmate here
}

fn samp2_seek_1w(c: &mut Chess) {
    let mut mlist = MoveList::new();
    c.move_gen(&mut mlist);
    for i in 0..mlist.count {
        let m = mlist.moves[i];
        c.do_move(&m);
        // if black can't escape checkmate and here it is
        if samp2_seek_1b(c) {
            println!("Go {} to checkmate in 2 moves", m.to_uci());
        }
        c.undo_move();
    }
}

pub fn sample2() {
    // Set position and simple search

    // Solve 2 move checkmate puzzle.
    // This puzzle was created by Frank Healey,
    // and published in 5 Family Herald on 7/17/1858.

    // 7R/1B1N4/8/3r4/1K2k3/8/5Q2/8 w
    // 1.Rd8 Kd3 2.Nc5#
    let mut c = Chess::new();
    c.set_by_fen("7R/1B1N4/8/3r4/1K2k3/8/5Q2/8 w");
    println!("{}", c.s_board());
    samp2_seek_1w(&mut c);
}

// ---------------------------------------------------------------------------
//  Demo program
// ---------------------------------------------------------------------------
fn main() {
    init_u64_chess();
    sample1();
    sample2();
}
