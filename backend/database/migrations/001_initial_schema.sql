-- Kaiora Migration 001: Minimal Privacy-Preserving Schema
-- Stores ONLY session pairing metadata, anonymous participant preferences,
-- SHA-256 hashed auth tokens, and validated ISL video asset metadata.
-- Intentionally contains NO chat transcript, audio, or raw video tables.

CREATE TABLE IF NOT EXISTS communication_sessions (
    id CHAR(36) NOT NULL,
    session_code VARCHAR(16) NOT NULL,
    status ENUM('active', 'closed', 'expired') NOT NULL DEFAULT 'active',
    created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    expires_at DATETIME(6) NOT NULL,
    closed_at DATETIME(6) NULL,
    PRIMARY KEY (id),
    UNIQUE KEY uq_session_code (session_code),
    KEY idx_session_status_expires (status, expires_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS session_participants (
    id CHAR(36) NOT NULL,
    session_id CHAR(36) NOT NULL,
    role ENUM('host', 'guest') NOT NULL,
    display_label VARCHAR(32) NOT NULL,
    preferred_language ENUM('en', 'ta') NOT NULL DEFAULT 'en',
    kaiora_enabled TINYINT(1) NOT NULL DEFAULT 1,
    token_hash CHAR(64) NOT NULL,
    joined_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    last_seen_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    PRIMARY KEY (id),
    UNIQUE KEY uq_token_hash (token_hash),
    UNIQUE KEY uq_session_role (session_id, role),
    CONSTRAINT fk_participant_session
        FOREIGN KEY (session_id) REFERENCES communication_sessions (id)
        ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS isl_video_assets (
    id INT UNSIGNED NOT NULL AUTO_INCREMENT,
    gloss_key VARCHAR(64) NOT NULL,
    language ENUM('en', 'ta') NOT NULL,
    display_text VARCHAR(255) NOT NULL,
    video_filename VARCHAR(255) NOT NULL,
    validation_status ENUM('pending', 'approved', 'rejected') NOT NULL DEFAULT 'pending',
    reviewer_note VARCHAR(255) NULL,
    created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    PRIMARY KEY (id),
    UNIQUE KEY uq_gloss_language (gloss_key, language),
    KEY idx_validation_status (validation_status)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
