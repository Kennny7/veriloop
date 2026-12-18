import { Injectable, inject } from '@angular/core';
import { HttpClient, HttpHeaders } from '@angular/common/http';
import { firstValueFrom } from 'rxjs';
import {
  DemoPreset,
  MetadataTableRecord,
  QueryResponse,
  RuleRecord,
  TokenResponse,
  UserProfile,
  VerifyResponse,
} from './models';

@Injectable({ providedIn: 'root' })
export class ApiService {
  private readonly http = inject(HttpClient);
  private readonly base = '/api';

  private headers(token?: string | null): HttpHeaders {
    let h = new HttpHeaders({ 'Content-Type': 'application/json' });
    if (token) {
      h = h.set('Authorization', `Bearer ${token}`);
    }
    return h;
  }

  getPresets(): Promise<DemoPreset[]> {
    return firstValueFrom(this.http.get<DemoPreset[]>(`${this.base}/demo/presets`));
  }

  getReady(): Promise<Record<string, unknown>> {
    return firstValueFrom(this.http.get<Record<string, unknown>>(`${this.base}/ready`));
  }

  runQuery(body: {
    query: string;
    max_retries: number;
    strict_mode: boolean;
    force_route: string;
    include_trace: boolean;
  }): Promise<QueryResponse> {
    return firstValueFrom(this.http.post<QueryResponse>(`${this.base}/query`, body));
  }

  runVerify(body: {
    claim_or_answer: string;
    query_context: string;
    contexts: string[];
    strict_mode: boolean;
  }): Promise<VerifyResponse> {
    return firstValueFrom(this.http.post<VerifyResponse>(`${this.base}/verify`, body));
  }

  listRules(): Promise<RuleRecord[]> {
    return firstValueFrom(this.http.get<RuleRecord[]>(`${this.base}/rules`));
  }

  createRule(
    body: {
      pattern: string;
      rule_type: string;
      instruction: string;
      rewrite_hint: string;
      preferred_route: string;
    },
    token: string,
  ): Promise<RuleRecord> {
    return firstValueFrom(
      this.http.post<RuleRecord>(`${this.base}/rules`, body, { headers: this.headers(token) }),
    );
  }

  toggleRule(ruleId: string, active: boolean, token: string): Promise<RuleRecord> {
    return firstValueFrom(
      this.http.patch<RuleRecord>(
        `${this.base}/rules/${ruleId}?active=${active}`,
        {},
        { headers: this.headers(token) },
      ),
    );
  }

  deleteRule(ruleId: string, token: string): Promise<{ deleted: boolean }> {
    return firstValueFrom(
      this.http.delete<{ deleted: boolean }>(`${this.base}/rules/${ruleId}`, {
        headers: this.headers(token),
      }),
    );
  }

  listMetadata(): Promise<MetadataTableRecord[]> {
    return firstValueFrom(this.http.get<MetadataTableRecord[]>(`${this.base}/metadata`));
  }

  ingestDocument(
    body: { title: string; content: string; metadata: Record<string, unknown> },
    token: string,
  ): Promise<Record<string, unknown>> {
    return firstValueFrom(
      this.http.post<Record<string, unknown>>(`${this.base}/ingest`, body, {
        headers: this.headers(token),
      }),
    );
  }

  seedDataset(forceDownload: boolean, token: string): Promise<Record<string, unknown>> {
    return firstValueFrom(
      this.http.post<Record<string, unknown>>(
        `${this.base}/seed?force_download=${forceDownload}`,
        {},
        { headers: this.headers(token) },
      ),
    );
  }

  getLogs(level = '', traceId = ''): Promise<{ count: number; logs: Record<string, unknown>[] }> {
    const params = new URLSearchParams({ limit: '80' });
    if (level) params.set('level', level);
    if (traceId) params.set('trace_id', traceId);
    return firstValueFrom(
      this.http.get<{ count: number; logs: Record<string, unknown>[] }>(
        `${this.base}/logs?${params.toString()}`,
      ),
    );
  }

  getAuditLogs(): Promise<{ count: number; audit_logs: Record<string, unknown>[] }> {
    return firstValueFrom(
      this.http.get<{ count: number; audit_logs: Record<string, unknown>[] }>(
        `${this.base}/audit-logs?limit=40`,
      ),
    );
  }

  login(email: string, password: string): Promise<TokenResponse> {
    return firstValueFrom(
      this.http.post<TokenResponse>(`${this.base}/auth/login`, { email, password }),
    );
  }

  register(email: string, full_name: string, password: string): Promise<TokenResponse> {
    return firstValueFrom(
      this.http.post<TokenResponse>(`${this.base}/auth/register`, { email, full_name, password }),
    );
  }

  me(token: string): Promise<UserProfile> {
    return firstValueFrom(
      this.http.get<UserProfile>(`${this.base}/auth/me`, { headers: this.headers(token) }),
    );
  }
}
