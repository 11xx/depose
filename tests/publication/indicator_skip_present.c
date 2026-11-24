#include <umber.h>

int __real_umber_draw(umber *graphics, umber_target *target, const umber_frame *frame, umber_record *record);

int __wrap_umber_draw(umber *graphics, umber_target *target, const umber_frame *frame, umber_record *record) {
    static int skips_remaining = 3;
    if (skips_remaining > 0) {
        skips_remaining--;
        return 1;
    }
    return __real_umber_draw(graphics, target, frame, record);
}
