import {ApiClient} from '../Api/ApiClient.js';
import {KeyService} from '../Api/KeyService.js';
import {LogService} from '../Api/LogService.js';
import {SessionService} from '../Api/SessionService.js';
import {HuginService} from '../Api/HuginService.js';
import {ModelService} from '../Api/ModelService.js';
import {SystemService} from '../Api/SystemService.js';
import {AuthService} from '../Auth/AuthService.js';
import {KeysTab} from '../Tabs/KeysTab.js';
import {LogsTab} from '../Tabs/LogsTab.js';
import {MemoryTab} from '../Tabs/MemoryTab.js';
import {SessionsTab} from '../Tabs/SessionsTab.js';
import {ModelsTab} from '../Tabs/ModelsTab.js';
import {NetViewTab} from '../Tabs/NetViewTab.js';
import {SystemTab} from '../Tabs/SystemTab.js';
import {TopologyTab} from '../Tabs/TopologyTab.js';
import {UsageTab} from '../Tabs/UsageTab.js';
import type {AuthState} from '../Types/AuthTypes.js';
import {ColorScheme} from '../Ui/ColorScheme.js';
import {Dom} from '../Ui/Dom.js';
import {Icons} from '../Ui/Icons.js';
import {LoginView} from '../Ui/LoginView.js';
import {TabHost} from '../Ui/TabHost.js';

/**
 * Composition root: wires services, tabs and the login/dashboard switch.
 * To add a tab (Heimdall 8.3, Rune status 7.7, …) construct it in
 * `createTabs()` — TabHost does the rest.
 */
export class AdminApp {

    private readonly api = new ApiClient();
    private readonly auth = new AuthService(this.api);
    private readonly keys = new KeyService(this.api);
    private readonly sessions = new SessionService(this.api);
    private readonly system = new SystemService(this.api);
    private readonly models = new ModelService(this.api);
    private readonly hugin = new HuginService(this.api);
    private readonly logs = new LogService(this.api);

    private readonly main: HTMLElement = Dom.byId('app');
    private readonly sessionLabel: HTMLElement = Dom.byId('session-label');
    private readonly logoutBtn: HTMLButtonElement = Dom.byId<HTMLButtonElement>('logout-btn');
    private readonly themeBtn: HTMLButtonElement = Dom.byId<HTMLButtonElement>('theme-btn');
    private readonly login = new LoginView((key) => this.onLogin(key));
    private tabHost: TabHost | null = null;

    public async start(): Promise<void> {
        this.api.onUnauthorized(() => {
            this.auth.forget();
            this.showLogin();
        });
        this.logoutBtn.addEventListener('click', () => void this.onLogout());
        this.logoutBtn.prepend(Icons.get('logout', 15));
        this.showTheme();
        this.themeBtn.addEventListener('click', () => {
            ColorScheme.cycle();
            this.showTheme();
        });

        const resumed = await this.auth.resume();

        if (resumed === null) {
            this.showLogin();
        } else {
            this.showDashboard(resumed);
        }
    }

    private createTabs(): TabHost {
        return new TabHost([
            new KeysTab(this.keys),
            new UsageTab(this.keys, this.system),
            new SessionsTab(this.sessions),
            new TopologyTab(this.models, this.sessions, this.system),
            new ModelsTab(this.models),
            new NetViewTab(this.hugin, this.models),
            new SystemTab(this.system),
            new MemoryTab(this.system),
            new LogsTab(this.logs)
        ]);
    }

    private async onLogin(adminKey: string): Promise<void> {
        this.showDashboard(await this.auth.login(adminKey));
    }

    private async onLogout(): Promise<void> {
        await this.auth.logout();
        this.showLogin();
    }

    private showTheme(): void {
        const pref = ColorScheme.preference();
        const label = pref === 'auto' ? 'Theme: system' : pref === 'light' ? 'Theme: light' : 'Theme: dark';

        this.themeBtn.replaceChildren(Icons.get(pref === 'auto' ? 'auto' : pref === 'light' ? 'sun' : 'moon', 17));
        this.themeBtn.title = label;
        this.themeBtn.setAttribute('aria-label', label);
    }

    private showLogin(): void {
        this.tabHost?.stop();
        this.tabHost = null;
        this.sessionLabel.textContent = 'not signed in';
        this.logoutBtn.hidden = true;
        this.login.mount(this.main);
    }

    private showDashboard(state: AuthState): void {
        this.sessionLabel.textContent = state.mode === 'bearer'
            ? `${state.label} (key in memory — reload signs out)`
            : state.label;
        this.logoutBtn.hidden = false;

        // Fresh tabs per login so no data of a previous session lingers.
        this.tabHost = this.createTabs();
        this.tabHost.mount(this.main);
        this.tabHost.start();
    }

}
