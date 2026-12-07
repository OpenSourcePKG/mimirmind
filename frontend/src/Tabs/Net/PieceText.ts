/**
 * Turns tokenizer pieces back into text. Byte-level BPE vocabularies (GPT-2
 * style: `Ġ` = space, `Ċ` = newline) store every byte as one printable
 * character; SentencePiece uses `▁` for a space and `<0xNN>` for raw bytes.
 * Pieces are joined as bytes first, so a character split across tokens
 * decodes correctly.
 */
export class PieceText {

    private static readonly byteOf: Map<string, number> = PieceText.buildByteMap();

    public static decode(pieces: string[]): string {
        const bytes: number[] = [];
        const enc = new TextEncoder();

        for (const piece of pieces) {
            const raw = /^<0x([0-9A-Fa-f]{2})>$/u.exec(piece);

            if (raw !== null) {
                bytes.push(parseInt(raw[1], 16));
                continue;
            }

            for (const ch of piece) {
                const b = ch === '▁' ? 0x20 : PieceText.byteOf.get(ch);

                if (b !== undefined) {
                    bytes.push(b);
                } else {
                    bytes.push(...enc.encode(ch));
                }
            }
        }

        return new TextDecoder('utf-8', {fatal: false}).decode(new Uint8Array(bytes));
    }

    /** GPT-2 bytes_to_unicode, inverted: printable bytes map to themselves, the rest to U+0100…. */
    private static buildByteMap(): Map<string, number> {
        const map = new Map<string, number>();
        let extra = 0;

        for (let b = 0; b < 256; b++) {
            const printable = (b >= 0x21 && b <= 0x7e) || (b >= 0xa1 && b <= 0xac) || (b >= 0xae && b <= 0xff);

            map.set(String.fromCodePoint(printable ? b : 256 + extra++), b);
        }

        return map;
    }

}
