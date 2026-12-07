/**
 * Inline stroke icons (24×24, currentColor) built with the DOM API — no
 * markup strings, nothing fetched (CSP: default-src 'self').
 */
export class Icons {

    private static readonly ns = 'http://www.w3.org/2000/svg';

    private static readonly paths: Record<string, string[]> = {
        keys: ['M15 7a4 4 0 1 1-3.9 5H9l-1.5 1.5L6 12l-1.5 1.5L3 12l2-2h6.1A4 4 0 0 1 15 7z', 'M16 11h.01'],
        usage: ['M4 20V10', 'M10 20V4', 'M16 20v-7', 'M22 20H2'],
        sessions: ['M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z', 'M9 11h.01', 'M13 11h.01', 'M17 11h.01'],
        topology: ['M12 5a2 2 0 1 0 0-.01', 'M5 19a2 2 0 1 0 0-.01', 'M19 19a2 2 0 1 0 0-.01', 'M12 7v5', 'M12 12l-5.5 5.5', 'M12 12l5.5 5.5'],
        models: ['M12 3l8 4.5v9L12 21l-8-4.5v-9z', 'M12 12l8-4.5', 'M12 12v9', 'M12 12L4 7.5'],
        net: ['M5 6a2 2 0 1 0 0-.01', 'M5 18a2 2 0 1 0 0-.01', 'M19 12a2 2 0 1 0 0-.01', 'M12 9a2 2 0 1 0 0-.01', 'M12 15a2 2 0 1 0 0-.01',
            'M7 6.5l3 2', 'M7 17.5l3-2', 'M7 7l3 7', 'M7 17l3-7', 'M14 9.5l3 2', 'M14 14.5l3-2'],
        system: ['M3 12h4l3-8 4 16 3-8h4'],
        memory: ['M6 4h12v16H6z', 'M9 4v16', 'M6 9h12', 'M6 15h12', 'M3 7h3', 'M3 12h3', 'M3 17h3', 'M18 7h3', 'M18 12h3', 'M18 17h3'],
        logs: ['M4 5h16v14H4z', 'M7 10l3 2-3 2', 'M12 15h5'],
        sun: ['M12 16a4 4 0 1 0 0-8 4 4 0 0 0 0 8z', 'M12 2v2', 'M12 20v2', 'M4.9 4.9l1.4 1.4', 'M17.7 17.7l1.4 1.4', 'M2 12h2', 'M20 12h2', 'M4.9 19.1l1.4-1.4', 'M17.7 6.3l1.4-1.4'],
        moon: ['M21 13A9 9 0 1 1 11 3a7 7 0 0 0 10 10z'],
        auto: ['M12 3a9 9 0 1 0 0 18z', 'M12 3a9 9 0 0 1 0 18'],
        logout: ['M15 4h4v16h-4', 'M10 8l-4 4 4 4', 'M6 12h10'],
        refresh: ['M20 11a8 8 0 1 0-2.3 5.7', 'M20 4v7h-7']
    };

    public static get(name: string, size = 18): SVGSVGElement {
        const svg = document.createElementNS(Icons.ns, 'svg');

        svg.setAttribute('viewBox', '0 0 24 24');
        svg.setAttribute('width', String(size));
        svg.setAttribute('height', String(size));
        svg.setAttribute('fill', 'none');
        svg.setAttribute('stroke', 'currentColor');
        svg.setAttribute('stroke-width', '1.8');
        svg.setAttribute('stroke-linecap', 'round');
        svg.setAttribute('stroke-linejoin', 'round');
        svg.setAttribute('aria-hidden', 'true');
        svg.classList.add('icon');

        for (const d of Icons.paths[name] ?? []) {
            const path = document.createElementNS(Icons.ns, 'path');

            path.setAttribute('d', d);
            svg.append(path);
        }

        return svg;
    }

}
