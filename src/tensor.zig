const std = @import("std");



pub const Tensor = struct {
    allocator: std.mem.Allocator,
    data: []f64,
    shape: []usize,
    strides: []usize,

    


    fn elementCount(shape: []usize) error{ShapeTooLarge}!usize {
        var count: usize = 1;

        for (shape) |dim| {
            const result = @mulWithOverflow(count, dim);

            if (result[1] != 0) {
                return error.ShapeTooLarge;
            }

            count = result[0];
        }

        return count;
    }

    
    pub fn fromFlat(allocator: std.mem.Allocator, shape: []usize, values: []f64) !Tensor {
        const count: usize = try elementCount(shape);

        if (values.len != count) {
            return error.DataLengthMismatch;
        }

        const data = try allocator.dupe(f64, values);
        errdefer allocator.free(data);

        return Tensor{
            .allocator = allocator,
            .data = data,
            .shape = try allocator.dupe(usize, shape),
        };

    }


    pub fn numel(self: Tensor) usize {
        return self.data.len;
    }


    fn rank(self: Tensor) usize {
        return self.shape.len;
    }

   
    pub fn deinit(self: *Tensor) void {
        self.*.allocator.free(self.*.data);
        self.*.data = &.{};

        self.*.allocator.free(self.*.shape);
        self.*.shape = &.{};

        self.*.allocator.free(self.*.strides);
        self.*.strides = &.{};
    }


    fn computeStrides(allocator: std.mem.Allocator, shape: []usize) error{OutOfMemory, ShapeTooLarge}![]usize {
        const strides = try allocator.alloc(usize, shape.len);
        errdefer allocator.free(strides);

        var tmp: usize = 1;
        var i = shape.len;

        while (i > 0) {
            i -= 1;
            strides[i] = tmp;

            if (i > 0) {
                const result = @mulWithOverflow(tmp, shape[i]);
                if (result[1] != 0) return error.ShapeTooLarge;
                tmp = result[0];
            }
        }

        return strides;

    }

};

