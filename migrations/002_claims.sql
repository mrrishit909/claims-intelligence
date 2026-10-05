-- Domain model. Names follow the blueprint's persistence model; additions are marked (+).

CREATE TABLE policies (
  id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, policy_number text NOT NULL, product text NOT NULL, effective_from date NOT NULL, effective_to date NOT NULL,
  coverage_json jsonb NOT NULL, deductible numeric NOT NULL, UNIQUE (tenant_id, policy_number));
SELECT enable_tenant_rls('policies');

CREATE TABLE parties (
  id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, party_type text NOT NULL, canonical_name text NOT NULL, identifiers_hash jsonb NOT NULL,
  entity_id uuid NOT NULL, first_seen timestamptz NOT NULL);                                                        -- (+) the resolved real-world entity
CREATE INDEX parties_entity ON parties (entity_id);
SELECT enable_tenant_rls('parties');

CREATE TABLE claims (
  id uuid PRIMARY KEY, policy_id uuid NOT NULL REFERENCES policies, claim_number text NOT NULL, loss_type text NOT NULL, loss_at timestamptz NOT NULL, reported_at timestamptz NOT NULL,
  status text NOT NULL, reserve numeric, assigned_to uuid,
  tenant_id uuid NOT NULL REFERENCES tenants, injury boolean NOT NULL DEFAULT false, fraud_confirmed boolean, confirmed_at timestamptz,     -- (+)
  UNIQUE (tenant_id, claim_number));
CREATE INDEX claims_policy ON claims (policy_id);
SELECT enable_tenant_rls('claims');

CREATE TABLE claim_parties (claim_id uuid REFERENCES claims, party_id uuid REFERENCES parties, role text, PRIMARY KEY (claim_id, party_id, role));
CREATE INDEX claim_parties_party ON claim_parties (party_id, role);

CREATE TABLE media_blobs (sha256 text PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, content bytea NOT NULL, content_type text NOT NULL);   -- (+) stands in for object storage
SELECT enable_tenant_rls('media_blobs');

CREATE TABLE claim_documents (id uuid PRIMARY KEY, claim_id uuid NOT NULL REFERENCES claims, doc_type text NOT NULL, object_uri text NOT NULL, sha256 text NOT NULL, extracted jsonb NOT NULL);
CREATE TABLE claim_media (id uuid PRIMARY KEY, claim_id uuid NOT NULL REFERENCES claims, media_type text NOT NULL, object_uri text NOT NULL, captured_at timestamptz, metadata jsonb NOT NULL,
  UNIQUE (claim_id, object_uri));                                -- the same photo uploaded twice to a claim is stored once
CREATE TABLE damage_findings (id uuid PRIMARY KEY, media_id uuid NOT NULL REFERENCES claim_media ON DELETE CASCADE, object_class text NOT NULL, damage_type text NOT NULL, severity numeric NOT NULL,
  bbox jsonb NOT NULL, mask_uri text NOT NULL, confidence numeric NOT NULL,
  model_version text NOT NULL, status text NOT NULL DEFAULT 'proposed' CHECK (status IN ('proposed','confirmed','rejected')));                              -- (+)
CREATE TABLE estimates (id uuid PRIMARY KEY, claim_id uuid NOT NULL REFERENCES claims, source text NOT NULL, total_low numeric NOT NULL, total_high numeric NOT NULL, line_items jsonb NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now());                                                                   -- (+)
CREATE TABLE fraud_signals (id uuid PRIMARY KEY, claim_id uuid NOT NULL REFERENCES claims, signal_type text NOT NULL, score numeric NOT NULL, evidence jsonb NOT NULL, model_version text NOT NULL);
CREATE TABLE triage_decisions (id uuid PRIMARY KEY, claim_id uuid NOT NULL REFERENCES claims, route text NOT NULL, score numeric NOT NULL, reasons jsonb NOT NULL, decided_at timestamptz NOT NULL,
  overridden_by uuid);
CREATE INDEX damage_media ON damage_findings (media_id);
CREATE INDEX media_claim ON claim_media (claim_id);

CREATE TABLE graph_edges (id bigserial PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, src_type text NOT NULL, src_id uuid NOT NULL, relation text NOT NULL, dst_type text NOT NULL,
  dst_id uuid NOT NULL, weight numeric NOT NULL);
CREATE INDEX graph_src ON graph_edges (src_id);
CREATE INDEX graph_dst ON graph_edges (dst_id);
SELECT enable_tenant_rls('graph_edges');

CREATE TABLE feedback_labels (id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, claim_id uuid NOT NULL REFERENCES claims, target_type text NOT NULL, target_id uuid NOT NULL,
  label text NOT NULL, reason text NOT NULL, model_version text NOT NULL, actor_id uuid NOT NULL, created_at timestamptz NOT NULL DEFAULT now());           -- (+) model-feedback
SELECT enable_tenant_rls('feedback_labels');
