import { Component, ElementRef, OnInit, ViewChild, computed, inject, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { ApiService } from './api.service';
import {
  DemoPreset,
  MetadataTableRecord,
  QueryResponse,
  RuleRecord,
  UserProfile,
  VerifyResponse,
} from './models';

type TabName = 'query' | 'verify' | 'governance' | 'logs' | 'auth';
type ThemeChoice = 'light dark' | 'light' | 'dark';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App implements OnInit {
  private readonly api = inject(ApiService);

  @ViewChild('deleteDialog') deleteDialog?: ElementRef<HTMLDialogElement>;

  readonly activeTab = signal<TabName>('query');
  readonly themeMode = signal<ThemeChoice>('light dark');
  readonly busy = signal(false);
  readonly errorMsg = signal('');
  readonly noticeMsg = signal('');

  // Auth state
  readonly token = signal<string | null>(null);
  readonly currentUser = signal<UserProfile | null>(null);
  readonly isAdmin = computed(() => this.currentUser()?.role === 'admin');
  readonly authMode = signal<'login' | 'register'>('login');
  readonly showPassword = signal(false);
  authEmail = '';
  authPassword = '';
  authFullName = '';

  // Query tab state
  readonly presets = signal<DemoPreset[]>([]);
  queryText = 'quantum tunneling';
  maxRetries = 2;
  forceRoute = 'auto';
  strictMode = true;
  readonly queryResult = signal<QueryResponse | null>(null);

  // Verify tab state
  verifyClaim = 'John Hopfield won the 2024 Nobel Prize in Chemistry for protein folding.';
  verifyContextQuery = 'John Hopfield 2024 Nobel Prize';
  verifyManualContexts = '';
  readonly verifyResult = signal<VerifyResponse | null>(null);

  // Governance tab state
  readonly rules = signal<RuleRecord[]>([]);
  readonly metadataTables = signal<MetadataTableRecord[]>([]);
  readonly pendingDeleteRule = signal<RuleRecord | null>(null);
  newRulePattern = '';
  newRuleType = 'disambiguation';
  newRuleInstruction = '';
  newRuleHint = '';
  newRuleRoute = '';
  ingestTitle = '';
  ingestContent = '';

  // Observability tab state
  readonly readyInfo = signal<Record<string, unknown> | null>(null);
  readonly recentLogs = signal<Record<string, unknown>[]>([]);
  readonly auditLogs = signal<Record<string, unknown>[]>([]);
  logLevelFilter = '';
  logTraceFilter = '';

  ngOnInit(): void {
    try {
      const savedTheme = localStorage.getItem('color-scheme') as ThemeChoice | null;
      if (savedTheme === 'light' || savedTheme === 'dark') {
        this.themeMode.set(savedTheme);
      }
      const savedToken = localStorage.getItem('veriloop_token');
      if (savedToken) {
        this.token.set(savedToken);
        this.api
          .me(savedToken)
          .then((u) => this.currentUser.set(u))
          .catch(() => this.signOut());
      }
    } catch {
      // ignore storage errors
    }
    void this.loadInitialData();
  }

  async loadInitialData(): Promise<void> {
    try {
      const [presets, rules, meta, ready] = await Promise.all([
        this.api.getPresets(),
        this.api.listRules(),
        this.api.listMetadata(),
        this.api.getReady(),
      ]);
      this.presets.set(presets);
      this.rules.set(rules);
      this.metadataTables.set(meta);
      this.readyInfo.set(ready);
    } catch (err) {
      this.errorMsg.set(this.formatError(err));
    }
  }

  setTab(tab: TabName): void {
    this.activeTab.set(tab);
    this.errorMsg.set('');
    this.noticeMsg.set('');
    if (tab === 'governance') {
      void this.refreshGovernance();
    } else if (tab === 'logs') {
      void this.refreshLogs();
    }
  }

  setTheme(choice: ThemeChoice): void {
    this.themeMode.set(choice);
    const meta = document.querySelector('meta[name="color-scheme"]');
    if (meta) {
      meta.setAttribute('content', choice);
    }
    try {
      if (choice === 'light dark') {
        localStorage.removeItem('color-scheme');
      } else {
        localStorage.setItem('color-scheme', choice);
      }
    } catch {
      // ignore
    }
  }

  applyPreset(preset: DemoPreset): void {
    this.errorMsg.set('');
    this.noticeMsg.set('');
    if (preset.endpoint === '/query') {
      this.activeTab.set('query');
      this.queryText = String(preset.payload['query'] ?? '');
      this.maxRetries = Number(preset.payload['max_retries'] ?? 2);
      void this.submitQuery();
    } else {
      this.activeTab.set('verify');
      this.verifyClaim = String(preset.payload['claim_or_answer'] ?? '');
      this.verifyContextQuery = String(preset.payload['query_context'] ?? '');
      this.verifyManualContexts = '';
      void this.submitVerify();
    }
  }

  async submitQuery(): Promise<void> {
    if (!this.queryText.trim()) return;
    this.busy.set(true);
    this.errorMsg.set('');
    try {
      const res = await this.api.runQuery({
        query: this.queryText.trim(),
        max_retries: this.maxRetries,
        strict_mode: this.strictMode,
        force_route: this.forceRoute,
        include_trace: true,
      });
      this.queryResult.set(res);
      if (res.new_rule_learned) {
        this.noticeMsg.set(
          `Thinking updation persisted a new rule: "${String(res.new_rule_learned['pattern'] ?? '')}".`,
        );
        void this.refreshGovernance();
      }
    } catch (err) {
      this.errorMsg.set(this.formatError(err));
    } finally {
      this.busy.set(false);
    }
  }

  async submitVerify(): Promise<void> {
    if (!this.verifyClaim.trim()) return;
    this.busy.set(true);
    this.errorMsg.set('');
    try {
      const contexts = this.verifyManualContexts
        .split('\n---\n')
        .map((s) => s.trim())
        .filter(Boolean);
      const res = await this.api.runVerify({
        claim_or_answer: this.verifyClaim.trim(),
        query_context: this.verifyContextQuery.trim(),
        contexts,
        strict_mode: this.strictMode,
      });
      this.verifyResult.set(res);
    } catch (err) {
      this.errorMsg.set(this.formatError(err));
    } finally {
      this.busy.set(false);
    }
  }

  async refreshGovernance(): Promise<void> {
    try {
      const [rules, meta] = await Promise.all([this.api.listRules(), this.api.listMetadata()]);
      this.rules.set(rules);
      this.metadataTables.set(meta);
    } catch (err) {
      this.errorMsg.set(this.formatError(err));
    }
  }

  async submitNewRule(): Promise<void> {
    const tok = this.token();
    if (!tok || !this.newRulePattern.trim() || !this.newRuleInstruction.trim()) return;
    this.busy.set(true);
    this.errorMsg.set('');
    try {
      await this.api.createRule(
        {
          pattern: this.newRulePattern.trim(),
          rule_type: this.newRuleType,
          instruction: this.newRuleInstruction.trim(),
          rewrite_hint: this.newRuleHint.trim(),
          preferred_route: this.newRuleRoute,
        },
        tok,
      );
      this.newRulePattern = '';
      this.newRuleInstruction = '';
      this.newRuleHint = '';
      this.noticeMsg.set('Ontology rule saved and Redis cache invalidated.');
      await this.refreshGovernance();
    } catch (err) {
      this.errorMsg.set(this.formatError(err));
    } finally {
      this.busy.set(false);
    }
  }

  async toggleRule(rule: RuleRecord): Promise<void> {
    const tok = this.token();
    if (!tok) return;
    try {
      await this.api.toggleRule(rule.rule_id, !rule.active, tok);
      await this.refreshGovernance();
    } catch (err) {
      this.errorMsg.set(this.formatError(err));
    }
  }

  openDeleteRuleDialog(rule: RuleRecord): void {
    this.pendingDeleteRule.set(rule);
    this.deleteDialog?.nativeElement.showModal();
  }

  onDeleteDialogClose(): void {
    const dlg = this.deleteDialog?.nativeElement;
    if (!dlg) return;
    const action = dlg.returnValue;
    dlg.returnValue = '';
    const rule = this.pendingDeleteRule();
    this.pendingDeleteRule.set(null);
    if (action === 'confirm' && rule) {
      const tok = this.token();
      if (!tok) return;
      this.api
        .deleteRule(rule.rule_id, tok)
        .then(() => {
          this.noticeMsg.set(`Deleted rule "${rule.pattern}".`);
          return this.refreshGovernance();
        })
        .catch((err) => this.errorMsg.set(this.formatError(err)));
    }
  }

  async submitIngest(): Promise<void> {
    const tok = this.token();
    if (!tok || !this.ingestTitle.trim() || !this.ingestContent.trim()) return;
    this.busy.set(true);
    this.errorMsg.set('');
    try {
      const res = await this.api.ingestDocument(
        {
          title: this.ingestTitle.trim(),
          content: this.ingestContent.trim(),
          metadata: { source: 'dashboard_upload' },
        },
        tok,
      );
      this.ingestTitle = '';
      this.ingestContent = '';
      this.noticeMsg.set(`Document indexed (chunk_id: ${String(res['chunk_id'] ?? '')}).`);
    } catch (err) {
      this.errorMsg.set(this.formatError(err));
    } finally {
      this.busy.set(false);
    }
  }

  async triggerSeed(forceDownload: boolean): Promise<void> {
    const tok = this.token();
    if (!tok) return;
    this.busy.set(true);
    this.errorMsg.set('');
    try {
      const res = await this.api.seedDataset(forceDownload, tok);
      this.noticeMsg.set(
        `Dataset seeded: ${String(res['documents_indexed'] ?? 0)} documents indexed.`,
      );
      await this.refreshGovernance();
    } catch (err) {
      this.errorMsg.set(this.formatError(err));
    } finally {
      this.busy.set(false);
    }
  }

  async refreshLogs(): Promise<void> {
    try {
      const [ready, logs, audit] = await Promise.all([
        this.api.getReady(),
        this.api.getLogs(this.logLevelFilter, this.logTraceFilter),
        this.api.getAuditLogs(),
      ]);
      this.readyInfo.set(ready);
      this.recentLogs.set(logs.logs);
      this.auditLogs.set(audit.audit_logs);
    } catch (err) {
      this.errorMsg.set(this.formatError(err));
    }
  }

  async submitAuth(): Promise<void> {
    this.busy.set(true);
    this.errorMsg.set('');
    this.noticeMsg.set('');
    try {
      const res =
        this.authMode() === 'login'
          ? await this.api.login(this.authEmail.trim(), this.authPassword)
          : await this.api.register(this.authEmail.trim(), this.authFullName.trim(), this.authPassword);
      this.token.set(res.access_token);
      this.currentUser.set(res.user);
      this.authPassword = '';
      try {
        localStorage.setItem('veriloop_token', res.access_token);
      } catch {
        // ignore
      }
      this.noticeMsg.set(`Signed in as ${res.user.email} (${res.user.role}).`);
    } catch (err) {
      this.errorMsg.set(this.formatError(err));
    } finally {
      this.busy.set(false);
    }
  }

  signOut(): void {
    this.token.set(null);
    this.currentUser.set(null);
    try {
      localStorage.removeItem('veriloop_token');
    } catch {
      // ignore
    }
    this.noticeMsg.set('Signed out.');
  }

  statusBadgeClass(status: string): string {
    if (status === 'grounded' || status === 'entailed' || status === 'ok') return 'badge badge-ok';
    if (status === 'partially_grounded' || status === 'retry' || status === 'warning') {
      return 'badge badge-warn';
    }
    return 'badge badge-err';
  }

  objectKeys(obj: Record<string, unknown> | null | undefined): string[] {
    return obj ? Object.keys(obj) : [];
  }

  prettyJson(val: unknown): string {
    try {
      return JSON.stringify(val, null, 2);
    } catch {
      return String(val);
    }
  }

  private formatError(err: unknown): string {
    if (err && typeof err === 'object') {
      const rec = err as { error?: { detail?: string }; message?: string };
      if (rec.error?.detail) return rec.error.detail;
      if (rec.message) return rec.message;
    }
    return 'Request failed. Confirm the VeriLoop API is running.';
  }
}
