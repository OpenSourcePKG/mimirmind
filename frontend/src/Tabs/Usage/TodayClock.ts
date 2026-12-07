import {DayClock, paletteColor} from 'jsngraph/widget';
import type {KeyService} from '../../Api/KeyService.js';
import type {ApiKeyEntry} from '../../Types/KeyTypes.js';
import {ColorScheme} from '../../Ui/ColorScheme.js';
import {Dom} from '../../Ui/Dom.js';
import {UsageClockItems} from './UsageClockItems.js';

/** Token use of every key over today on one 24 h dial (jsNGraph DayClock, 8.34.12). */
export class TodayClock {

    public readonly element: HTMLElement;
    private readonly dial: HTMLElement = Dom.el('div', {class: 'day-clock'});
    private readonly legend: HTMLElement = Dom.el('ul', {class: 'day-legend'});
    private clock: DayClock | null = null;

    public constructor(private readonly keys: KeyService) {
        this.element = Dom.el('section', {class: 'today'},
            Dom.el('h3', {}, 'Today'),
            Dom.el('div', {class: 'today-row'}, this.dial, this.legend));
    }

    public async update(list: ApiKeyEntry[]): Promise<void> {
        const now = new Date();
        const dayStart = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
        const usedToday = list.filter((k) => k.last_used_at != null && Date.parse(k.last_used_at) >= dayStart);
        const usage = await Promise.all(usedToday.map((k) => this.keys.usage(k.id)));
        const items = UsageClockItems.build(usedToday, usage, now, paletteColor);

        if (this.clock === null) {
            const clock = new DayClock(this.dial, {theme: ColorScheme.current(), live: true, nowLabel: 'Now', size: 300});

            this.clock = clock;
            ColorScheme.watch((scheme) => clock.setTheme(scheme));
        }

        this.clock.setItems(items);
        this.legend.replaceChildren(...(items.length === 0
            ? [Dom.el('li', {class: 'muted'}, 'No requests today.')]
            : items.map((it) => Dom.el('li', {}, `${it.start.toTimeString().slice(0, 5)}–${it.end.toTimeString().slice(0, 5)} ${it.label}`))));
    }

}
