import { useEffect, useId, useState } from 'react';
import {
  SETTINGS,
  SETTINGS_SECTIONS,
  type NamedSecret,
  type SettingKey,
  type SettingSpec,
  type Settings,
  type SettingsSection,
} from '@shared/settings';
import { invoke } from '../../lib/bridge';
import { notifyError } from '../../state/notifications';
import { useSettings } from '../../state/settings';
import { Button } from '../../ui/Button';
import { Connections } from './Connections';
import { useSettingsSection } from './section';
import styles from './SettingsEditor.module.css';

const KEYS = Object.keys(SETTINGS) as SettingKey[];

/** Settings that only apply in some configurations. */
const VISIBLE_WHEN: Partial<Record<SettingKey, (values: Settings) => boolean>> = {
  'agent.askThreshold': (values) => values['agent.conversations'] === 'ask',
};

/** A line under a setting, where its label alone leaves a question. */
const NOTES: Partial<Record<SettingKey, string>> = {
  'agent.conversations':
    'Auto hands a conversation off to a new one at 45% of the model’s context window, carrying your standing instructions and where the work stands. /new, /handoff, /compact and /context work in every mode.',
  'agent.askThreshold':
    'A message that would go on past this point waits for you to continue, compact, start fresh or hand off.',
};

function NumberField({ id, spec, value, onChange }: FieldProps<number>) {
  const [draft, setDraft] = useState(String(value));
  if (spec.type !== 'number') return null;
  const commit = () => {
    const parsed = Number(draft);
    if (Number.isFinite(parsed)) onChange(parsed);
    else setDraft(String(value));
  };
  return (
    <div className={styles.inline}>
      <input
        id={id}
        className={styles.input}
        type="number"
        min={spec.min}
        max={spec.max}
        step={spec.step ?? 1}
        value={draft}
        onChange={(event) => setDraft(event.target.value)}
        onBlur={commit}
        onKeyDown={(event) => event.key === 'Enter' && commit()}
        style={{ width: 96 }}
      />
      {spec.unit ? <span className={styles.unit}>{spec.unit}</span> : null}
    </div>
  );
}

function StringField({ id, spec, value, onChange }: FieldProps<string>) {
  const [draft, setDraft] = useState(value);
  if (spec.type !== 'string') return null;
  const commit = (next = draft) => {
    if (next !== value) onChange(next);
  };
  const browse = async () => {
    const path = await invoke('dialog:openFile', spec.label);
    if (path) {
      setDraft(path);
      commit(path);
    }
  };
  return (
    <div className={styles.inline}>
      <input
        id={id}
        className={styles.input}
        spellCheck={false}
        value={draft}
        onChange={(event) => setDraft(event.target.value)}
        onBlur={() => commit()}
        onKeyDown={(event) => event.key === 'Enter' && commit()}
      />
      {spec.browse ? <Button onClick={() => void browse()}>Browse</Button> : null}
    </div>
  );
}

interface FieldProps<T> {
  id: string;
  spec: SettingSpec;
  value: T;
  onChange(value: T): void;
}

function SettingRow({ settingKey }: { settingKey: SettingKey }) {
  const id = useId();
  const spec: SettingSpec = SETTINGS[settingKey];
  const value = useSettings((state) => state.values[settingKey]);
  const set = useSettings((state) => state.set);
  const update = (next: unknown) => set(settingKey, next as never);

  if (spec.type === 'boolean') {
    return (
      <div className={styles.row}>
        <label className={styles.checkbox}>
          <input
            type="checkbox"
            checked={value as boolean}
            onChange={(e) => update(e.target.checked)}
          />
          {spec.label}
        </label>
      </div>
    );
  }

  return (
    <div className={styles.row}>
      <label htmlFor={id} className={styles.label}>
        {spec.label}
      </label>
      {spec.type === 'enum' ? (
        <select
          id={id}
          className={styles.select}
          value={value as string}
          onChange={(event) => update(event.target.value)}
        >
          {spec.options.map((option) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
      ) : spec.type === 'number' ? (
        // Keyed by value so the draft resets when the setting changes elsewhere.
        <NumberField
          key={String(value)}
          id={id}
          spec={spec}
          value={value as number}
          onChange={update}
        />
      ) : (
        <StringField
          key={String(value)}
          id={id}
          spec={spec}
          value={value as string}
          onChange={update}
        />
      )}
      {NOTES[settingKey] ? <span className={styles.status}>{NOTES[settingKey]}</span> : null}
    </div>
  );
}

function SecretRow({
  secretKey,
  label,
  stored,
  onChanged,
}: {
  secretKey: NamedSecret;
  label: string;
  stored: boolean;
  onChanged(): void;
}) {
  const id = useId();
  const [draft, setDraft] = useState('');

  const save = async (value: string | null) => {
    try {
      await invoke('secrets:set', secretKey, value);
      setDraft('');
      onChanged();
    } catch (error) {
      notifyError(error);
    }
  };

  return (
    <div className={styles.row}>
      <label htmlFor={id} className={styles.label}>
        {label}
      </label>
      <div className={styles.inline}>
        <input
          id={id}
          className={styles.input}
          type="password"
          autoComplete="off"
          spellCheck={false}
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={(event) => event.key === 'Enter' && draft && void save(draft)}
        />
        <Button disabled={!draft} onClick={() => void save(draft)}>
          Save
        </Button>
        {stored ? (
          <Button variant="danger" onClick={() => void save(null)}>
            Remove
          </Button>
        ) : null}
      </div>
      <span className={styles.status}>{stored ? 'Stored' : 'Not set'}</span>
    </div>
  );
}

/** The Hugging Face token, for downloading gated models. */
function HuggingFace({ section }: { section: SettingsSection }) {
  const [status, setStatus] = useState<Record<NamedSecret, boolean> | null>(null);
  const refresh = () => {
    invoke('secrets:status').then(setStatus).catch(notifyError);
  };
  useEffect(refresh, []);
  if (!status || section !== 'Connections') return null;
  return (
    <SecretRow
      secretKey="huggingface.token"
      label="Hugging Face token"
      stored={status['huggingface.token']}
      onChanged={refresh}
    />
  );
}

/** The name and email git signs commits with, in every repository on this computer. */
function GitIdentity({ section }: { section: SettingsSection }) {
  const nameId = useId();
  const emailId = useId();
  const [saved, setSaved] = useState<{ name: string; email: string } | null>(null);
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  useEffect(() => {
    if (section !== 'Git') return;
    invoke('git:globalIdentity')
      .then((identity) => {
        const next = { name: identity.name ?? '', email: identity.email ?? '' };
        setSaved(next);
        setName(next.name);
        setEmail(next.email);
      })
      .catch(notifyError);
  }, [section]);
  if (section !== 'Git' || !saved) return null;
  const changed = name.trim() !== saved.name || email.trim() !== saved.email;
  const save = async () => {
    try {
      const result = await invoke('git:identity', name, email, true);
      if (!result.ok) throw new Error(result.message);
      setSaved({ name: name.trim(), email: email.trim() });
    } catch (error) {
      notifyError(error);
    }
  };
  return (
    <>
      <div className={styles.row}>
        <label htmlFor={nameId} className={styles.label}>
          Commit name
        </label>
        <input
          id={nameId}
          className={styles.input}
          value={name}
          spellCheck={false}
          onChange={(event) => setName(event.target.value)}
        />
      </div>
      <div className={styles.row}>
        <label htmlFor={emailId} className={styles.label}>
          Commit email
        </label>
        <div className={styles.inline}>
          <input
            id={emailId}
            className={styles.input}
            type="email"
            value={email}
            spellCheck={false}
            onChange={(event) => setEmail(event.target.value)}
          />
          <Button disabled={!changed || !name.trim() || !email.trim()} onClick={() => void save()}>
            Save
          </Button>
        </div>
        <span className={styles.status}>
          Saved in Git’s own settings for every repository. A repository can still set its own.
        </span>
      </div>
    </>
  );
}

export function SettingsEditor() {
  const section = useSettingsSection((state) => state.section);
  const setSection = (next: SettingsSection) => useSettingsSection.setState({ section: next });
  const values = useSettings((state) => state.values);
  const keys = KEYS.filter(
    (key) => SETTINGS[key].section === section && (VISIBLE_WHEN[key]?.(values) ?? true),
  );

  return (
    <div className={styles.settings}>
      <nav className={styles.nav} aria-label="Settings sections">
        {SETTINGS_SECTIONS.map((name) => (
          <button
            key={name}
            type="button"
            className={styles.navItem}
            aria-current={name === section ? 'page' : undefined}
            onClick={() => setSection(name)}
          >
            {name}
          </button>
        ))}
      </nav>
      <div className={styles.content}>
        <h2 className={styles.heading}>{section}</h2>
        <form className={styles.form} onSubmit={(event) => event.preventDefault()}>
          {section === 'Connections' ? <Connections /> : null}
          {keys.map((key) => (
            <SettingRow key={key} settingKey={key} />
          ))}
          <HuggingFace section={section} />
          <GitIdentity section={section} />
        </form>
      </div>
    </div>
  );
}
