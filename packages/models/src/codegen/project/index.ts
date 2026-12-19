/**
 * Python projects for models: the model as a package split into modules, scripts to
 * train and run it, tests, and the weights and input the app ran with. A project stands
 * alone with its own pyproject.toml, or goes into an existing project as one package.
 */
export * from './layout';
export * from './names';
export { networkProject, type NetworkProjectPlan } from './network';
export { transformerProject, type TransformerProjectPlan } from './transformer';
