#include "bms_can_bridge.h"

#define OFFSET_STATUS 0x00u
#define OFFSET_PACK 0x01u
#define OFFSET_END 0x02u
#define OFFSET_CELLS 0x10u
#define OFFSET_TEMPERATURES 0x20u

/* Bytes are written one by one, so the code does not depend on endianness. */
static void put16(uint8_t *data, uint16_t value)
{
    data[0] = (uint8_t)(value & 0xFFu);
    data[1] = (uint8_t)(value >> 8);
}

static void put32(uint8_t *data, uint32_t value)
{
    put16(data, (uint16_t)(value & 0xFFFFu));
    put16(data + 2, (uint16_t)(value >> 16));
}

static bool send_values(const int16_t *values, uint8_t count, uint32_t offset,
                        bms_can_send_t send)
{
    uint8_t data[8];
    for (uint8_t first = 0; first < count; first = (uint8_t)(first + 4u)) {
        for (uint8_t i = 0; i < 4u; i++) {
            const uint8_t index = (uint8_t)(first + i);
            const int16_t value = index < count ? values[index] : BMS_INVALID;
            put16(&data[2u * i], (uint16_t)value);
        }
        if (!send(BMS_CAN_BASE_ID + offset + first / 4u, data)) {
            return false;
        }
    }
    return true;
}

bool bms_can_send_scan(const bms_scan_t *scan, uint8_t counter, bms_can_send_t send)
{
    uint8_t data[8];

    if (scan->n_cells < 1u || scan->n_cells > BMS_MAX_CELLS ||
        scan->n_temperatures < 1u || scan->n_temperatures > BMS_MAX_TEMPERATURES) {
        return false;
    }

    put32(data, scan->uptime_ms);
    data[4] = counter;
    data[5] = scan->n_cells;
    data[6] = scan->n_temperatures;
    data[7] = BMS_CAN_VERSION;
    if (!send(BMS_CAN_BASE_ID + OFFSET_STATUS, data)) {
        return false;
    }

    put32(data, scan->current_valid ? (uint32_t)scan->current_mA : 0u);
    put32(&data[4], scan->stack_voltage_mV);
    if (!send(BMS_CAN_BASE_ID + OFFSET_PACK, data) ||
        !send_values(scan->cell_voltage_200uV, scan->n_cells, OFFSET_CELLS, send) ||
        !send_values(scan->temperature_dC, scan->n_temperatures, OFFSET_TEMPERATURES,
                     send)) {
        return false;
    }

    /* The end frame closes the scan, so it must be the last one on the bus. */
    put32(data, scan->balancing_mask);
    put16(&data[4], scan->faults);
    data[6] = counter;
    data[7] = scan->current_valid ? 1u : 0u;
    return send(BMS_CAN_BASE_ID + OFFSET_END, data);
}
