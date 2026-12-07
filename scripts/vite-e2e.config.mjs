// Wraps Open WebUI's Vite config for e2e-build without sourcemaps or gzip size reporting.
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

export default async (env) => {
	const require = createRequire(resolve(process.cwd(), 'package.json'));
	const vitePkgPath = require.resolve('vite/package.json');
	const vitePkg = JSON.parse(readFileSync(vitePkgPath, 'utf8'));
	const dotExport = vitePkg.exports?.['.']?.import;
	const entry = (typeof dotExport === 'string' ? dotExport : dotExport?.default) ?? vitePkg.main;
	const { loadConfigFromFile, mergeConfig } = await import(
		pathToFileURL(resolve(dirname(vitePkgPath), entry)).href
	);
	const loaded = await loadConfigFromFile(env, undefined, process.cwd());
	if (!loaded) {
		throw new Error(`No Vite config found in ${process.cwd()}`);
	}
	const base = typeof loaded.config === 'function' ? await loaded.config(env) : loaded.config;
	return mergeConfig(base, {
		build: {
			sourcemap: false,
			reportCompressedSize: false
		}
	});
};
