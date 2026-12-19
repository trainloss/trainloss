import type { ArchitectureSpec } from '@trainloss/models';
import type { Lesson } from './model';
import type { Trained } from './train';

/** What the page asks the training worker for. */
export interface SmallRequest {
  key: string;
  spec: ArchitectureSpec;
  vocab: number;
  tokens: number;
  lesson: Lesson;
}

/** The trained small model, or why training failed. */
export type SmallResponse = { key: string; trained: Trained } | { key: string; error: string };
