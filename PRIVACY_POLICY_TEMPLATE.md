# Privacy Policy — Draft Template

**Status: draft. Replace every bracketed placeholder and obtain appropriate legal review before publishing.**

Effective date: `[DATE]`

`[COMPANY_NAME]` ("we", "us", or "our") operates Chat With Docs Image (the "Service"). Questions about this policy can be sent to `[PRIVACY_EMAIL]`.

## Information we process

- Account information: OIDC subject, email address, display name, and workspace memberships when OIDC login is enabled.
- Local account information: username, PBKDF2 password hash, login lockout records, and audit events when local accounts are enabled.
- Uploaded content: documents, images, extracted text, OCR results, document metadata, chat questions, answers, citations, feedback, and exports.
- Operational information: processing-job status, latency, model usage, estimated cost, error information, and security events. Structured application logs are intended to exclude credentials, prompts, answers, and document context.

## How uploaded documents are processed

The Service extracts text and metadata from uploaded files. PDF and image files may be processed with OCR. The Service creates search embeddings and uses them to retrieve relevant document passages for answers.

When Gemini Cloud is selected, document content and prompts needed for the requested operation are sent to Google Gemini. When Ollama Offline is selected and correctly configured, processing uses the configured Ollama service instead. Users should not upload confidential information unless their organization has approved the selected processing provider.

## Where information is stored

The production configuration stores application records in PostgreSQL, source files and exports in the configured object storage service, and temporary processing jobs in Redis. Local development may store data under `APP_DATA_DIR` in SQLite, JSON, and FAISS files. Storage providers and regions for a particular deployment are listed in that deployment's service documentation.

## Retention and deletion

The configured deployment retention values control expiry of exports, completed job records, model-usage records, and untracked object-storage files. Users may delete collections through the Service where that feature is available. To request account or data deletion, contact `[PRIVACY_EMAIL]`.

## Security

We use access controls, workspace scoping, password hashing for local accounts, encrypted provider connections where supported, and operational monitoring intended to protect the Service. No method of transmission or storage is completely secure.

## Service providers

Replace this section with the providers actually used by the deployment, including links to their privacy policies and the purpose for which each provider receives data:

- `[OIDC_PROVIDER]` — authentication.
- Google Gemini — model inference and embeddings when Gemini Cloud is selected.
- `[OBJECT_STORAGE_PROVIDER]` — source files and exports.
- `[DATABASE_PROVIDER]` — application records and indexed document data.
- `[MONITORING_PROVIDER]` — error and performance monitoring, if enabled.

## Your rights and contact

Depending on your location, you may have rights to access, correct, export, or delete personal information. Contact `[PRIVACY_EMAIL]` with requests. We may need to verify your identity before completing a request.

## Changes

We may update this policy from time to time. We will publish the updated effective date with the revised policy.

