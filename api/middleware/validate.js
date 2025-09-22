import { z } from "zod";

const FeaturesSchema = z.object({
  distance_km: z.coerce.number().min(0).max(1e4),
  traffic_index: z.coerce.number().min(0).max(1),
  weather_severity: z.coerce.number().int().min(0).max(10),
  pickup_hour: z.coerce.number().int().min(0).max(23),
  weekday: z.coerce.number().int().min(0).max(6),
  is_holiday: z.coerce.number().int().min(0).max(1),
});

export function requireFeatures(req, res, next) {
  if (!req.body || typeof req.body !== "object")
    return res.status(400).json({ error: "Body must be JSON" });

  if (!req.body.features || typeof req.body.features !== "object" || Array.isArray(req.body.features))
    return res.status(400).json({ error: "Body.features must be an object" });

  const parsed = FeaturesSchema.safeParse(req.body.features);
  if (!parsed.success) {
    const issues = parsed.error.issues.map(i => ({
      path: i.path.join("."), message: i.message
    }));
    return res.status(400).json({ error: "Validation failed", issues });
  }

  // Replace with cleaned/coerced, strip extras
  req.body.features = parsed.data;
  next();
}
