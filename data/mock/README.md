# Mock prototype data

- Every value in this folder is synthetic and exists only to demonstrate the Step 2 and Step 3 workflow.
- `plot_verification_mock.csv` supplies fictional groundwater use, well salinity and soil salinity for the 25 shortlisted plot IDs.
- `blending_inputs_mock.csv` supplies fictional irrigation demand, target water salinity and Ma Hawa water salinity.
- The plot IDs, map coordinates and historical groundwater bands come from the real screening output. They do not make the fictional measurements true.
- Run `python -m sabkhaguard.mock_data`, then run the blending command documented in the project README to rebuild the prototype outputs.
- Do not use these records for farm decisions, field validation, model accuracy claims or Ma Hawa sizing.
