import type {LogLine} from '../../Types/LogTypes.js';
import {Dom} from '../../Ui/Dom.js';

export type LogLevel = 'trace' | 'debug' | 'info' | 'warn' | 'error' | 'plain';

/** Level detection and the DOM row of one captured line. */
export class LogLineView {

    private static readonly levelRe = /\[(TRACE|DEBUG|INFO|WARN|ERROR)\s*\]/u;
    private static readonly order: Record<LogLevel, number> = {trace: 0, debug: 1, plain: 2, info: 2, warn: 3, error: 4};

    /** Logger lines carry `[LEVEL]`; other output counts as plain, `fatal` / `error:` as error. */
    public static level(text: string): LogLevel {
        const m = LogLineView.levelRe.exec(text);

        if (m !== null) {
            return m[1].toLowerCase() as LogLevel;
        }

        return /\bfatal\b|\berror:/iu.test(text) ? 'error' : 'plain';
    }

    public static atLeast(level: LogLevel, min: LogLevel): boolean {
        return LogLineView.order[level] >= LogLineView.order[min];
    }

    public static render(line: LogLine, level: LogLevel): HTMLElement {
        const d = new Date(line.t);
        const time = `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}:${String(d.getSeconds()).padStart(2, '0')}`;

        return Dom.el('div', {class: `log-line log-${level}${line.stream === 'stdout' ? ' log-stdout' : ''}`},
            Dom.el('span', {class: 'log-time'}, time), line.text);
    }

    public static marker(text: string): HTMLElement {
        return Dom.el('div', {class: 'log-line log-marker'}, text);
    }

}
