import type { InputSchema, ToolDefinition } from './types';

/** A tool's input schema: an object with these fields, nothing else. */
export function toolSchema(
  properties: Record<string, { type: string; description: string }>,
  required: string[],
): InputSchema {
  return { type: 'object', properties, required, additionalProperties: false };
}

/** Checks an input against its tool's schema. Returns the problem, or null. */
export function invalidInput(tool: ToolDefinition, input: unknown): string | null {
  if (!input || typeof input !== 'object' || Array.isArray(input)) return 'Input must be an object';
  const values = input as Record<string, unknown>;
  for (const name of tool.schema.required) {
    if (values[name] === undefined) return `Missing ${name}`;
  }
  for (const [name, value] of Object.entries(values)) {
    const property = tool.schema.properties[name];
    if (!property) return `Unknown field ${name}`;
    const type = Number.isInteger(value) ? 'integer' : typeof value;
    const matches =
      property.type === 'integer'
        ? type === 'integer'
        : property.type === 'number'
          ? typeof value === 'number'
          : type === property.type;
    const article = /^[aeiou]/.test(property.type) ? 'an' : 'a';
    if (!matches) return `${name} must be ${article} ${property.type}`;
  }
  return null;
}

/** Replaces the one occurrence of `oldText`. Throws when it occurs zero or several times. */
export function replaceOnce(text: string, oldText: string, newText: string): string {
  if (!oldText) throw new Error('old_text is empty');
  const first = text.indexOf(oldText);
  if (first === -1)
    throw new Error('old_text was not found. Read the file and copy the text exactly.');
  if (text.indexOf(oldText, first + 1) !== -1) {
    throw new Error('old_text occurs more than once. Include more surrounding lines.');
  }
  return text.slice(0, first) + newText + text.slice(first + oldText.length);
}
