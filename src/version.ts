import { version } from "../package.json";

/**
 * The SDK's version, for `telemetry.sdk.version` and the OTLP scope version.
 * Read from package.json when the package is bundled, so a release bump that
 * changes package.json alone is complete.
 */
export const SDK_VERSION: string = version;
